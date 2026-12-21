#!/usr/bin/env python3
"""Addendum A Diagnostic:
  1. Direct 4-chip FP32 all_reduce accuracy vs torch on known-magnitude inputs (num_links=1 and 2).
  2. Prefill length scan (64, 128, 256, 512, 608, 1024) on pinned vs cand to find the exact
     first length where cand departs from pinned (PCC, max_abs, top-1).
  3. Per-sublayer output dump at L=1024 (and L=608) on pinned, compared on cand to pinpoint
     the exact first sublayer with max_abs > 1e-3!

Usage:
  run_p1_bisect_prefill_layers.py pinned
  run_p1_bisect_prefill_layers.py cand
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.ops import all_reduce_tp
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")
REF_PT = Path("/home/ttuser/work/nemochonk/raw/p1_addendum_a_pinned_ref.pt")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def main() -> int:
    pin = sys.argv[1] if len(sys.argv) > 1 else "pinned"
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/p1_addendum_a_{pin}.json")
    ref_data = torch.load(REF_PT, map_location="cpu") if (pin == "cand" and REF_PT.exists()) else {}
    saved = {"logits": {}, "layers_1024": {}}

    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    para = (
        "In distributed systems engineering, deterministic state transitions and explicit memory ownership "
        "prevent silent corruption across concurrent execution streams. Each shard processes an independent "
        "slice of the hidden dimension while synchronizing reductions over the ring interconnect. "
    )
    long_toks = tok.format_chat([{"role": "user", "content": para * 40}], reasoning_effort="medium")

    res = {"pin": pin, "ar_fp32_direct": {}, "length_scan": {}, "layer_bisect_1024": []}

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=420) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)

        # 1. Direct 4-chip FP32 all_reduce vs exact torch 4*x across known magnitudes & link counts
        g = torch.Generator().manual_seed(123)
        x_base = torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32)
        for label, scale in (("mag_1", 1.0), ("mag_10", 10.0), ("fine_1p1e4", -1.0)):
            if scale > 0:
                x_c = x_base * scale
            else:
                x_c = torch.ones(1, 1, 32, 3072, dtype=torch.float32) + 1e-4 * torch.arange(3072, dtype=torch.float32).view(1, 1, 1, 3072)
            ref_sum = x_c * 4.0
            for nl in (1, 2):
                x_tt = ttnn.from_torch(x_c, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep)
                y_tt = all_reduce_tp(x_tt, num_links=nl, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=False)
                ttnn.synchronize_device(md)
                y0 = ttnn.to_torch(ttnn.get_device_tensors(y_tt)[0]).float()
                err = (y0 - ref_sum).abs()
                key = f"{label}_links{nl}"
                res["ar_fp32_direct"][key] = {
                    "max_abs": round(float(err.max().item()), 8),
                    "mean_abs": round(float(err.mean().item()), 8),
                    "rel_max": round(float(err.max().item() / max(ref_sum.abs().max().item(), 1e-9)), 8),
                }
                print(f"[AR FP32 {key:18s}] max_abs={err.max().item():.6e} mean_abs={err.mean().item():.6e} rel={res['ar_fp32_direct'][key]['rel_max']:.6e}", flush=True)
                x_tt.deallocate(True); y_tt.deallocate(True)

        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )

        # 2. CPU FP32 reference comparison at L=512, 1024, 2048 (same seq_2048 as pinned validation)
        cpu_ref_path = Path("/home/ttuser/work/scratch/sweep_cpu_ref_2048.pt")
        res["vs_cpu_ref"] = {}
        if cpu_ref_path.exists():
            cref = torch.load(cpu_ref_path, map_location="cpu", weights_only=False)
            seq_2048 = cref["seq_2048"]
            for L in (512, 1024, 2048):
                st = model.init_states(max_seq_len=2048)
                lg = prefill_chunked(
                    model, seq_2048[:L], st, chunk_size=min(L, 2048), session=sess,
                    sync_final_device_state=False, return_all_logits=False,
                    use_k3=True, aligned_wy_split=True,
                ).float().cpu().reshape(-1)
                clg = cref["logits"][L].float().reshape(-1)
                c_top5 = torch.topk(clg, 5).indices.tolist()
                m_top5 = torch.topk(lg, 5).indices.tolist()
                entry = {
                    "pcc_vs_cpu": round(pcc(lg, clg), 6),
                    "max_abs_vs_cpu": round(float((lg - clg).abs().max().item()), 5),
                    "mean_abs_vs_cpu": round(float((lg - clg).abs().mean().item()), 5),
                    "top1_card": m_top5[0],
                    "top1_cpu": c_top5[0],
                    "top1_eq_cpu": (m_top5[0] == c_top5[0]),
                    "top5_overlap_cpu": len(set(m_top5) & set(c_top5)),
                }
                saved["logits"][f"cpu_{L}"] = lg
                if "logits" in ref_data and f"cpu_{L}" in ref_data["logits"]:
                    rlg = ref_data["logits"][f"cpu_{L}"].float().reshape(-1)
                    entry["pcc_vs_pinned"] = round(pcc(lg, rlg), 6)
                    entry["top1_eq_pinned"] = (m_top5[0] == int(rlg.argmax().item()))
                res["vs_cpu_ref"][str(L)] = entry
                print(f"[vs CPU L={L:4d}] {entry}", flush=True)
                for s in st.values():
                    s.deallocate()

        # 3. Length scan: 64, 128, 256, 512, 608, 1024 on para prompt
        for L in (64, 128, 256, 512, 608, 1024):
            st = model.init_states(max_seq_len=2048)
            lg = prefill_chunked(
                model, long_toks[:L], st, chunk_size=min(L, 2048), session=sess,
                sync_final_device_state=False, return_all_logits=False,
                use_k3=True, aligned_wy_split=True,
            ).float().cpu().reshape(-1)
            saved["logits"][str(L)] = lg
            t1 = int(lg.argmax().item())
            entry = {"top1": t1}
            if "logits" in ref_data and str(L) in ref_data["logits"]:
                rlg = ref_data["logits"][str(L)].float().reshape(-1)
                entry["pcc_vs_pinned"] = round(pcc(lg, rlg), 6)
                entry["max_abs_vs_pinned"] = round(float((lg - rlg).abs().max().item()), 5)
                entry["mean_abs_vs_pinned"] = round(float((lg - rlg).abs().mean().item()), 5)
                entry["top1_eq_pinned"] = (t1 == int(rlg.argmax().item()))
            res["length_scan"][str(L)] = entry
            print(f"[Scan L={L:4d}] {entry}", flush=True)
            for s in st.values():
                s.deallocate()

        # 4. Per-sublayer output dump at L=1024 via prefill_chunked's built-in layer_hook
        layer_snaps = {}

        def _hook(name: str, t: ttnn.Tensor, C_val: int):
            t0 = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
            layer_snaps[name] = t0.reshape(-1, t.shape[-1])[-1].cpu()

        st = model.init_states(max_seq_len=2048)
        _ = prefill_chunked(
            model, long_toks[:1024], st, chunk_size=1024, session=sess,
            sync_final_device_state=False, return_all_logits=False,
            use_k3=True, aligned_wy_split=True, layer_hook=_hook,
        )
        for s in st.values():
            s.deallocate()

        saved["layers_1024"] = layer_snaps
        if "layers_1024" in ref_data:
            first_big = None
            for k, v in layer_snaps.items():
                if k in ref_data["layers_1024"]:
                    rv = ref_data["layers_1024"][k]
                    d = float((v - rv).abs().max().item())
                    r = pcc(v, rv)
                    res["layer_bisect_1024"].append({"layer": k, "max_abs": round(d, 6), "pcc": round(r, 6)})
                    if first_big is None and d > 1e-3:
                        first_big = {"layer": k, "max_abs": round(d, 6), "pcc": round(r, 6)}
                    if d > 1e-3:
                        print(f"  [L1024 {k:12s}] max_abs={d:.6f} pcc={r:.6f}", flush=True)
            res["first_layer_gt_1e3"] = first_big
            print(f"FIRST LAYER > 1e-3 AT L=1024: {first_big}", flush=True)

        model.deallocate()

    if pin == "pinned":
        torch.save(saved, REF_PT)

    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
