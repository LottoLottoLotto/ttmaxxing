#!/usr/bin/env python3
"""Stage P1 1-chip probe: built-in ttnn DSA ops (`indexer_score_dsa` + `topk_large_indices` + `sparse_sdpa`)
and `moe_grouped_topk` (E=512, top-10) on real NemoChonk dimensions at 32K, 122K, 250K.

Staged protocol: 1 chip, deadline 60 s, no engine code touched.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import torch
import ttnn

from ttmx.backend.ttnn.lifecycle import SingleDeviceSession


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = (af.norm() * bf.norm()).item()
    return 1.0 if denom == 0.0 else float((af @ bf).item() / denom)


def _find_op(paths):
    for mod, name in paths:
        if mod is not None and hasattr(mod, name):
            return getattr(mod, name), f"{mod.__name__}.{name}"
    return None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/ttuser/work/nemochonk-b7/raw/p1_builtin_dsa_1chip.json")
    ap.add_argument("--deadline", type=float, default=60.0)
    args = ap.parse_args()

    out: Dict[str, Any] = {"stage": "P1_builtin_dsa_1chip", "ops_found": {}, "depths": {}}

    exp = getattr(ttnn, "experimental", None)
    quasar = getattr(exp, "quasar", None) if exp is not None else None
    ds_pf = getattr(exp, "deepseek_prefill", None) if exp is not None else None
    xfm = getattr(ttnn, "transformer", None)

    op_idx, name_idx = _find_op([(exp, "indexer_score_dsa"), (quasar, "indexer_score_dsa")])
    op_topk, name_topk = _find_op([(exp, "topk_large_indices"), (quasar, "topk_large_indices")])
    op_sdpa, name_sdpa = _find_op([(xfm, "sparse_sdpa"), (exp, "sparse_sdpa")])
    op_moe, name_moe = _find_op([(ds_pf, "moe_grouped_topk"), (exp, "moe_grouped_topk")])

    out["ops_found"] = {
        "indexer_score_dsa": name_idx,
        "topk_large_indices": name_topk,
        "sparse_sdpa": name_sdpa,
        "moe_grouped_topk": name_moe,
        "sparse_kv_format_attrs": [a for a in dir(getattr(xfm, "SparseKVFormat", None) or object()) if not a.startswith("_")],
    }
    print(f"[P1-1chip] ops found: {json.dumps(out['ops_found'])}", flush=True)

    with SingleDeviceSession(device_id=0, deadline_s=args.deadline) as sess:
        dev = sess.device
        torch.manual_seed(42)

        # --- Probe A: moe_grouped_topk (E=512, n_groups=1, top-10) ---
        if op_moe is not None:
            try:
                C_m = 4096
                scores_pt = torch.randn((1, 1, C_m, 512), dtype=torch.float32) * 0.5
                bias_pt = torch.randn((1, 1, 1, 512), dtype=torch.float32) * 0.1
                bias_b = bias_pt.expand(1, 1, C_m, 512).contiguous()
                sc_tt = ttnn.from_torch(scores_pt, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
                bi_tt = ttnn.from_torch(bias_b, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
                # Warmup
                w_tt, i_tt = op_moe(sc_tt, bi_tt, n_groups=1, summed_experts_per_group=1, topk_groups=1, n_activated_experts=10, route_scale=1.0, score_func="sigmoid")
                ttnn.synchronize_device(dev)
                w_tt.deallocate(True); i_tt.deallocate(True)
                t0 = time.perf_counter()
                w_tt, i_tt = op_moe(sc_tt, bi_tt, n_groups=1, summed_experts_per_group=1, topk_groups=1, n_activated_experts=10, route_scale=1.0, score_func="sigmoid")
                ttnn.synchronize_device(dev)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                out["moe_grouped_topk_e512_k10"] = {
                    "supported": True,
                    "ms_1layer_c4096": round(dt_ms, 3),
                    "ms_28layers_c4096": round(dt_ms * 28, 2),
                    "w_shape": list(w_tt.shape),
                    "i_shape": list(i_tt.shape),
                }
                w_tt.deallocate(True); i_tt.deallocate(True); sc_tt.deallocate(True); bi_tt.deallocate(True)
            except Exception as e:
                out["moe_grouped_topk_e512_k10"] = {"supported": False, "error": f"{type(e).__name__}: {e}"}
            print(f"[P1-1chip] moe_grouped_topk(E=512,K=10): {out['moe_grouped_topk_e512_k10']}", flush=True)

        if op_idx is None or op_topk is None or op_sdpa is None:
            print("[P1-1chip] Missing required DSA op(s); stopping.", flush=True)
            Path(args.out).write_text(json.dumps(out, indent=2))
            return 1

        # --- Probe B: Built-in DSA pipeline at 32K, 122K, 250K ---
        # Real NemoChonk dims: C=4096, idx_heads=4, idx_dim=128, topk=2048, Q heads=16 (padded to 32), head_dim=256 (kv=[V|K] -> 512)
        T_max = 253952  # 249,856 + 4,096 (exact 250K chunk pos1)
        C_full = 4096
        K_sel = 2048
        # Sub-chunk queries to 1024 so score [1, 1, 1024, 253952] BF16 = 520 MB fits comfortably in DRAM
        q_sub = 1024
        n_sub = C_full // q_sub

        # Pre-allocate full T_max K_idx [1, 1, T_max, 128] BF16 tiled and KV [1, 1, T_max, 512] BF16 ROW_MAJOR
        k_idx_pt = (torch.randn((1, 1, T_max, 128), dtype=torch.bfloat16) * 0.5)
        k_idx_tt = ttnn.from_torch(k_idx_pt, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

        v_pt = torch.randn((1, 1, T_max, 256), dtype=torch.bfloat16) * 0.5
        k_pt = torch.randn((1, 1, T_max, 256), dtype=torch.bfloat16) * 0.5
        kv_pt = torch.cat([v_pt, k_pt], dim=-1).contiguous()  # [1, 1, T_max, 512] = [V | K]
        kv_tt = ttnn.from_torch(kv_pt, device=dev, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

        # Query sub-chunk: idx_q [1, 4, q_sub, 128], idx_w [1, 1, q_sub, 4], q_sdpa [1, 32, q_sub, 512] = [0 | Q]
        iq_pt = torch.randn((1, 4, q_sub, 128), dtype=torch.bfloat16) * 0.5
        iw_pt = torch.randn((1, 1, q_sub, 4), dtype=torch.bfloat16) * 0.5
        q_real_pt = torch.randn((1, 16, q_sub, 256), dtype=torch.bfloat16) * 0.5
        q_pad_pt = torch.zeros((1, 32, q_sub, 512), dtype=torch.bfloat16)
        q_pad_pt[:, :16, :, 256:] = q_real_pt  # [0 | Q] so q . [V | K] == Q . K!

        iq_tt = ttnn.from_torch(iq_pt, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        iw_tt = ttnn.from_torch(iw_pt, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        q_tt = ttnn.from_torch(q_pad_pt, device=dev, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

        kv_fmt = getattr(xfm.SparseKVFormat, "BFLOAT16", None) or getattr(xfm.SparseKVFormat, "BF16", None)
        scale = 256.0 ** -0.5

        t_probe0 = time.perf_counter()
        prog_counts = []
        for label, pos1 in (("32K", 32768), ("122K", 126976), ("250K", 253952)):
            if time.perf_counter() - t_probe0 > args.deadline:
                raise TimeoutError(f"Probe deadline {args.deadline}s exceeded at {label}")
            pos0 = pos1 - C_full

            # Warmup 1 sub-chunk
            sc_w = op_idx(iq_tt, k_idx_tt, iw_tt, chunk_start_idx=pos0, kv_len=pos1)
            idx_w = op_topk(sc_w, k=K_sel, valid_length=pos1)
            out_w = op_sdpa(q_tt, kv_tt, idx_w, 256, kv_format=kv_fmt, scale=scale)
            ttnn.synchronize_device(dev)

            # Accuracy check vs FP32 CPU reference on first 16 query rows at 32K (fast on CPU)
            acc = {}
            if label == "32K":
                n_check = 16
                idx_dev = ttnn.to_torch(idx_w)[0, 0, :n_check, :].to(torch.int64)
                out_dev = ttnn.to_torch(out_w)[0, :16, :n_check, :].float()  # [16, n_check, 256]

                # FP32 CPU reference
                iq_f = iq_pt[0, :, :n_check, :].float()  # [4, n_check, 128]
                iw_f = iw_pt[0, 0, :n_check, :].float()  # [n_check, 4]
                ki_f = k_idx_pt[0, 0, :pos1, :].float()  # [pos1, 128]
                # score[s, t] = sum_h relu(q_h[s] . k[t]) * w[s, h]
                sc_cpu = torch.zeros((n_check, pos1), dtype=torch.float32)
                for h_i in range(4):
                    sc_cpu += torch.relu(iq_f[h_i] @ ki_f.T) * iw_f[:, h_i : h_i + 1]
                # Causal mask
                for r in range(n_check):
                    sc_cpu[r, pos0 + r + 1 :] = float("-inf")
                ref_idx = torch.topk(sc_cpu, k=K_sel, dim=-1).indices  # [n_check, 2048]
                overlaps = []
                for r in range(n_check):
                    s_ref = set(ref_idx[r].tolist())
                    s_dev = set(idx_dev[r].tolist())
                    overlaps.append(len(s_ref & s_dev))
                # FP32 attention output using ref_idx vs dev_idx
                q_f = q_real_pt[0, :, :n_check, :].float()  # [16, n_check, 256]
                k_f = k_pt[0, 0, :pos1, :].float()
                v_f = v_pt[0, 0, :pos1, :].float()
                out_cpu = torch.zeros((16, n_check, 256), dtype=torch.float32)
                for r in range(n_check):
                    sel = ref_idx[r]
                    att = torch.softmax((q_f[:, r, :] @ k_f[sel].T) * scale, dim=-1)  # [16, 2048]
                    out_cpu[:, r, :] = att @ v_f[sel]
                acc = {
                    "n_rows_checked": n_check,
                    "topk_overlap_min": min(overlaps),
                    "topk_overlap_mean": round(sum(overlaps) / len(overlaps), 2),
                    "out_pcc_vs_fp32_cpu": round(_pcc(out_dev, out_cpu), 6),
                    "out_max_abs_vs_fp32_cpu": round(float((out_dev - out_cpu).abs().max().item()), 5),
                }

            sc_w.deallocate(True); idx_w.deallocate(True); out_w.deallocate(True)

            # Timed run: measure each stage over n_sub sub-chunks (= full C=4096, 1 layer)
            t_idx = t_topk = t_sdpa = 0.0
            for si in range(n_sub):
                t0 = time.perf_counter()
                sc = op_idx(iq_tt, k_idx_tt, iw_tt, chunk_start_idx=pos0 + si * q_sub, kv_len=pos1)
                ttnn.synchronize_device(dev)
                t1 = time.perf_counter()
                ind = op_topk(sc, k=K_sel, valid_length=pos1)
                ttnn.synchronize_device(dev)
                t2 = time.perf_counter()
                o = op_sdpa(q_tt, kv_tt, ind, 256, kv_format=kv_fmt, scale=scale)
                ttnn.synchronize_device(dev)
                t3 = time.perf_counter()
                t_idx += (t1 - t0) * 1000.0
                t_topk += (t2 - t1) * 1000.0
                t_sdpa += (t3 - t2) * 1000.0
                sc.deallocate(True); ind.deallocate(True); o.deallocate(True)

            n_prog = int(dev.num_program_cache_entries()) if hasattr(dev, "num_program_cache_entries") else -1
            prog_counts.append((label, n_prog))
            tot_1l = t_idx + t_topk + t_sdpa
            row = {
                "pos1": pos1,
                "C": C_full,
                "q_sub": q_sub,
                "ms_1layer": {
                    "indexer_score_dsa": round(t_idx, 2),
                    "topk_large_indices": round(t_topk, 2),
                    "sparse_sdpa": round(t_sdpa, 2),
                    "total": round(tot_1l, 2),
                },
                "ms_8layers": {
                    "indexer_score_dsa": round(t_idx * 8, 1),
                    "topk_large_indices": round(t_topk * 8, 1),
                    "sparse_sdpa": round(t_sdpa * 8, 1),
                    "total": round(tot_1l * 8, 1),
                },
                "prog_cache_entries": n_prog,
                "accuracy_32k": acc if acc else None,
            }
            out["depths"][label] = row
            print(f"[P1-1chip] {label}: 8L total={tot_1l*8:.1f}ms (idx={t_idx*8:.1f}, topk={t_topk*8:.1f}, sdpa={t_sdpa*8:.1f}) prog={n_prog} acc={acc}", flush=True)

        out["prog_cache_invariant_across_depths"] = (len({p for _, p in prog_counts}) == 1)
        k_idx_tt.deallocate(True); kv_tt.deallocate(True); iq_tt.deallocate(True); iw_tt.deallocate(True); q_tt.deallocate(True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"[P1-1chip] Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
