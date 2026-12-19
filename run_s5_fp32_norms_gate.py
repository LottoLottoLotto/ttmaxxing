"""S5 Gate: Full-model traced M=1/M=4 latency + verify==plain + rollback + statistical routing gate
for D2 WideRMSNorm(out_fp32=True) + 2-tile batched D3-GDP.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.mtp import MTPHeadTT
from nemochonk_tt.spec_runner import NemoChonkSpecRunner
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_PT = Path("/home/ttuser/work/scratch/audit_cpu_ref_256.pt")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/s5_fp32_norms_gate.json")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def main():
    ref_all = torch.load(REF_PT, map_location="cpu", weights_only=False)
    results = {"stage": "S5 D2-FP32-norms + 2-tile D3-GDP Full Gate"}

    with DeviceSession(trace_region_size=512 * 1024 * 1024, deadline_s=360) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )

        # 1. Traced M=1, M=4 latency + verify==plain + rollback (NemoChonkSpecRunner)
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=2048, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))
        toks = [1, 100, 200, 300, 400, 500, 600, 700]

        sr.reset_states()
        plain_lgs = []
        for p, tid in enumerate(toks):
            _, lg = sr.step_m1(tid, p, return_logits=True)
            plain_lgs.append(lg.clone())

        sr.reset_states()
        for p in range(4):
            sr.step_m1(toks[p], p, return_logits=False)
        _, ver_lgs = sr.step_verify_M(toks[4:8], 4, 4, return_logits=True)
        m4_max = max(float((ver_lgs[i] - plain_lgs[4 + i]).abs().max().item()) for i in range(4))

        sr.rollback_gdp(1)
        _, lg_rb = sr.step_m1(toks[6], 6, return_logits=True)
        rb_max = float((lg_rb - plain_lgs[6]).abs().max().item())

        # Latency (50 iters M=1, 25 iters M=4)
        sr.reset_states()
        for p in range(8):
            sr.step_m1(toks[p], p, return_logits=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for i in range(50):
            sr.step_m1(toks[i % 8], 8 + i, return_logits=False)
        ttnn.synchronize_device(md)
        m1_ms = (time.perf_counter() - t0) * 1e3 / 50.0

        sr.reset_states()
        for p in range(8):
            sr.step_m1(toks[p], p, return_logits=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for i in range(25):
            sr.step_verify_M(toks[:4], 8 + i * 4, 4, return_logits=False)
        ttnn.synchronize_device(md)
        m4_ms = (time.perf_counter() - t0) * 1e3 / 25.0

        results["speed_and_exactness"] = {
            "m1_ms": round(m1_ms, 3),
            "m1_tok_s": round(1000.0 / m1_ms, 2),
            "m4_ms": round(m4_ms, 3),
            "verify_m4_vs_plain_max_abs": m4_max,
            "rollback_max_abs": rb_max,
        }
        print(
            f"[S5 D2-FP32] M=1={m1_ms:.2f} ms ({1000/m1_ms:.2f} tok/s) | M=4={m4_ms:.2f} ms | "
            f"ver_max={m4_max:.1e} | rb_max={rb_max:.1e}",
            flush=True,
        )
        assert m4_max == 0.0 and rb_max == 0.0
        sr.close()

        # 2. Statistical routing gate on p256_inst + p256 haystack (with D2-FP32 norms!)
        r = NemoChonkK1MegaRunner(m, sess, max_seq_len=2048, capture_now=False)
        r.use_k2 = True; r.use_d2 = True; r.use_d3_gdp = True
        tot_ov, tot_picks = 0, 0
        stat = {}
        for pname in ("p256_inst", "p256"):
            rd = ref_all[pname]
            ptoks = [int(x) for x in rd["token_ids"]]
            ref_lg = rd["logits"].float().reshape(-1)
            ref_rt_all = rd["routing_all"]

            r.reset_states()
            ov_all, picks_all = 0, 0
            last_lg, last_rt = None, None
            for pos, tid in enumerate(ptoks):
                is_last = (pos == len(ptoks) - 1)
                _, lg, rmap = r.step(tid, pos, return_logits=is_last, record_routing=True)
                for fi, ids in rmap.items():
                    r_layer = ref_rt_all[fi]
                    ref_set = set(r_layer[pos].tolist() if isinstance(r_layer, torch.Tensor) else r_layer[pos])
                    ov_all += len(set(ids) & ref_set)
                    picks_all += 10
                if is_last:
                    last_lg = lg.float().reshape(-1)
                    last_rt = rmap

            last_ov = sum(
                len(set(ids) & set(ref_rt_all[fi][-1].tolist() if isinstance(ref_rt_all[fi], torch.Tensor) else ref_rt_all[fi][-1]))
                for fi, ids in last_rt.items()
            )
            tot_ov += ov_all; tot_picks += picks_all
            stat[pname] = {
                "rt_all256_pct": round(100.0 * ov_all / picks_all, 3),
                "rt_last": f"{last_ov}/280",
                "pcc": round(pcc(last_lg, ref_lg), 6),
                "top1_eq": (int(last_lg.argmax().item()) == int(ref_lg.argmax().item())),
            }
        stat["aggregate_rt_pct"] = round(100.0 * tot_ov / tot_picks, 3)
        results["stat_gate_256"] = stat
        print(
            f"[S5 D2-FP32 stat gate] agg={stat['aggregate_rt_pct']:.3f}% | "
            f"inst={stat['p256_inst']['rt_all256_pct']:.3f}% (PCC={stat['p256_inst']['pcc']:.5f}, last={stat['p256_inst']['rt_last']}, top1={stat['p256_inst']['top1_eq']}) | "
            f"hay={stat['p256']['rt_all256_pct']:.3f}% (PCC={stat['p256']['pcc']:.5f}, last={stat['p256']['rt_last']}, top1={stat['p256']['top1_eq']})",
            flush=True,
        )

    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
