#!/usr/bin/env python3
"""S5 Precision Study: isolate the 3.6-point routing gap (89.6% card vs 93.2% upstream BF16 emul).

Tests on p256_inst + p256 (512 positions x 280 picks = 143,360 picks vs FP32 CPU ref):
  1. k1_lofi_bf16 (current baseline: K1 MathFidelity.LoFi + BF16 norm interfaces)
  2. k1_hifi4_bf16 (K1 MathFidelity.HiFi4 + BF16 norm interfaces) + exact traced ms/tok
  3. k1_hifi4_fp32_norms (K1 HiFi4 + FP32 norm outputs feeding all linears)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.moe import ShortcutMoETT
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_PT = Path("/home/ttuser/work/scratch/audit_cpu_ref_256.pt")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/s5_precision_study.json")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def eval_runner(r, ref_all, tag: str) -> dict:
    cfg_res = {}
    tot_ov, tot_picks = 0, 0
    for pname in ("p256_inst", "p256"):
        rd = ref_all[pname]
        toks = [int(x) for x in rd["token_ids"]]
        ref_lg = rd["logits"].float().reshape(-1)
        ref_rt_all = rd["routing_all"]

        r.reset_states()
        ov_all, picks_all = 0, 0
        last_lg, last_rt = None, None
        for pos, tid in enumerate(toks):
            is_last = (pos == len(toks) - 1)
            _, lg, rmap = r.step(tid, pos, return_logits=is_last, record_routing=True)
            for fi, ids in rmap.items():
                r_layer = ref_rt_all[fi]
                ref_set = set(r_layer[pos].tolist() if isinstance(r_layer, torch.Tensor) else r_layer[pos])
                ov_all += len(set(ids) & ref_set)
                picks_all += 10
            if is_last:
                last_lg = lg.float().reshape(-1)
                last_rt = rmap

        last_ov = 0
        for fi, ids in last_rt.items():
            r_layer = ref_rt_all[fi]
            ref_set = set(r_layer[-1].tolist() if isinstance(r_layer, torch.Tensor) else r_layer[-1])
            last_ov += len(set(ids) & ref_set)

        tot_ov += ov_all
        tot_picks += picks_all
        cfg_res[pname] = {
            "rt_all256_pct": round(100.0 * ov_all / picks_all, 3),
            "rt_last": f"{last_ov}/280",
            "pcc": round(pcc(last_lg, ref_lg), 6),
            "top1_eq": (int(last_lg.argmax().item()) == int(ref_lg.argmax().item())),
        }
    cfg_res["aggregate_rt_pct"] = round(100.0 * tot_ov / tot_picks, 3)
    print(
        f"[{tag:22s}] agg={cfg_res['aggregate_rt_pct']:.3f}% | "
        f"inst={cfg_res['p256_inst']['rt_all256_pct']:.3f}% (PCC={cfg_res['p256_inst']['pcc']:.5f}, last={cfg_res['p256_inst']['rt_last']}) | "
        f"hay={cfg_res['p256']['rt_all256_pct']:.3f}% (PCC={cfg_res['p256']['pcc']:.5f}, last={cfg_res['p256']['rt_last']})",
        flush=True,
    )
    return cfg_res


def main():
    ref_all = torch.load(REF_PT, map_location="cpu", weights_only=False)
    results = {"stage": "S5 Precision Study (K1 LoFi vs HiFi4 vs FP32 norm interfaces)"}

    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=420) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR,
            cache_dir=STOCK_CACHE, use_k1=True, k1_cache_dir=K1_CACHE,
            session=sess,
        )
        r = NemoChonkK1MegaRunner(m, sess, max_seq_len=2048, capture_now=False)
        r.use_k2 = True
        r.use_d2 = True
        r.use_d3_gdp = True

        # 1. Baseline: K1 LoFi + BF16 norm interfaces
        results["k1_lofi_bf16"] = eval_runner(r, ref_all, "k1_lofi_bf16")
        # Measure traced K1-only latency (LoFi vs HiFi4)
        moe_idx = next(b.ffn_idx for b in m.blocks if b.ffn_type == "E")
        moe0 = m.ffns[moe_idx]
        x1 = ttnn.from_torch(torch.randn(1, 1, 1, 768, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=r.rep, memory_config=ttnn.L1_MEMORY_CONFIG)
        def time_k1(exp_obj):
            exp_obj.run(x1, r.k1_bufs["sel"], r.k1_bufs["rw"], r.k1_bufs["h"], r.k1_bufs["out"])
            ttnn.synchronize_device(md)
            with sess.capture_trace("k1_tmp", cq_id=0):
                exp_obj.run(x1, r.k1_bufs["sel"], r.k1_bufs["rw"], r.k1_bufs["h"], r.k1_bufs["out"])
            try:
                for _ in range(10):
                    sess.execute_trace("k1_tmp", cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                t0 = time.perf_counter()
                for _ in range(100):
                    sess.execute_trace("k1_tmp", cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                us = (time.perf_counter() - t0) * 1e6 / 100.0
            finally:
                sess.release_trace("k1_tmp")
            return round(us, 2)

        lofi_us = time_k1(moe0.k1_experts)
        results["k1_lofi_bf16"]["k1_experts_us"] = lofi_us
        results["k1_lofi_bf16"]["k1_28L_ms"] = round(lofi_us * 28 / 1000, 3)

        # 2. Switch ALL 28 MoE layers' K1 to HiFi4 (clear cached programs so they recompile with HiFi4!)
        for ffn in m.ffns.values():
            if isinstance(ffn, ShortcutMoETT):
                ffn.k1_experts.math_fidelity = ttnn.MathFidelity.HiFi4
                ffn.k1_experts._caches = [ffn.k1_experts._caches[0].__class__(), ffn.k1_experts._caches[1].__class__()]
        results["k1_hifi4_bf16"] = eval_runner(r, ref_all, "k1_hifi4_bf16")
        hifi4_us = time_k1(moe0.k1_experts)
        results["k1_hifi4_bf16"]["k1_experts_us"] = hifi4_us
        results["k1_hifi4_bf16"]["k1_28L_ms"] = round(hifi4_us * 28 / 1000, 3)
        print(f"[K1 fidelity timing] LoFi={lofi_us:.1f} us ({lofi_us*28/1000:.2f} ms/28L) vs HiFi4={hifi4_us:.1f} us ({hifi4_us*28/1000:.2f} ms/28L) | delta=+{(hifi4_us-lofi_us)*28/1000:.2f} ms", flush=True)

        # 3. Also test FP32 norm interfaces (use_d2=False, monkey-patch exact_rmsnorm out_dtype -> float32!)
        import nemochonk_tt.ops as _ops
        import nemochonk_tt.traced_runner as _tr
        orig_norm = _ops.exact_rmsnorm
        def fp32_norm(x, w, eps, out_dtype=ttnn.bfloat16):
            return orig_norm(x, w, eps, out_dtype=ttnn.float32)
        _ops.exact_rmsnorm = fp32_norm
        _tr.exact_rmsnorm = fp32_norm
        r.use_d2 = False
        try:
            results["k1_hifi4_fp32_norms"] = eval_runner(r, ref_all, "k1_hifi4_fp32_norms")
        finally:
            _ops.exact_rmsnorm = orig_norm
            _tr.exact_rmsnorm = orig_norm
        x1.deallocate(True)

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
