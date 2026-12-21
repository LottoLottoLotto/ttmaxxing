"""Stage K1.1: Single-chip (device 0), 1 MoE layer, tiny dims (E=16, topk=2, latent=256, inter=256).

Tests:
  1. NemoChonkTopKRouting (rows=1, rows=2, plus explicit exact-tie test) vs sigmoid_bias_topk
  2. NemoChonkBatchedExperts (rows=1, rows=2) vs PyTorch FP32 clamped_relu2 MoE reference
  3. Zero device allocation check across repeated forward calls
Internal deadline: 30s (raises TimeoutError and closes device cleanly).
"""
from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import sigmoid_bias_topk
from nemochonk_tt.k1_moe import (
    NemoChonkBatchedExperts,
    NemoChonkTopKRouting,
    to_bank_sharded_bfp8,
)


class _Deadline(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Deadline("K1.1 internal 30s deadline reached")


def clamped_relu2_ref(x: torch.Tensor, scale: float = 16.0) -> torch.Tensor:
    y = torch.relu(scale * torch.tanh(x.float() / scale))
    return y * y


def quantize_to_fp4_like(w: torch.Tensor) -> torch.Tensor:
    """Round weights to 3-bit mantissa (exact in BFP8_B, matching MXFP4 weights)."""
    # Keep values simple powers-of-two / 0.125 grid so BFP8_B representation is exact
    return torch.round(w * 8.0) / 8.0


def metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
    af, bf = a.float().flatten(), b.float().flatten()
    diff = (af - bf).abs()
    pcc = float(torch.corrcoef(torch.stack([af, bf]))[0, 1].item())
    return {
        "pcc": round(pcc, 7),
        "max_abs": round(float(diff.max().item()), 6),
        "mean_abs": round(float(diff.mean().item()), 6),
        "ref_rms": round(float(bf.pow(2).mean().sqrt().item()), 6),
        "tt_rms": round(float(af.pow(2).mean().sqrt().item()), 6),
    }


def main():
    t0 = time.perf_counter()
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(30)

    E, TOPK, LATENT, INTER = 16, 2, 256, 256
    ROUTED_SCALE = 3.16
    torch.manual_seed(42)

    device = ttnn.open_device(device_id=0)
    results = {"stage": "K1.1", "dims": {"E": E, "topk": TOPK, "latent": LATENT, "inter": INTER}, "tests": {}}
    try:
        # Random MXFP4-like weights (exact in BFP8_B)
        w1_fp = quantize_to_fp4_like(torch.randn(E, LATENT, INTER) * 0.25)
        w2_fp = quantize_to_fp4_like(torch.randn(E, INTER, LATENT) * 0.25)

        w1_tt = to_bank_sharded_bfp8(device, w1_fp, num_experts=E, k_dim=LATENT, n_local=INTER)
        w2_tt = to_bank_sharded_bfp8(device, w2_fp, num_experts=E, k_dim=INTER, n_local=LATENT)
        ttnn.synchronize_device(device)

        for rows in (1, 2):
            x_fp = torch.randn(rows, LATENT, dtype=torch.bfloat16)
            logits_fp = torch.randn(rows, E, dtype=torch.float32) * 1.5
            biases_fp = torch.randn(E, dtype=torch.float32) * 0.3
            if rows == 1:
                # Inject an exact tie between expert 3 and expert 11 at the top!
                logits_fp[0, 3] = 2.0
                logits_fp[0, 11] = 2.0
                biases_fp[3] = 0.5
                biases_fp[11] = 0.5

            # CPU reference
            ref_ids, ref_w = sigmoid_bias_topk(logits_fp, biases_fp, topk=TOPK, routed_scale=ROUTED_SCALE)
            ref_out = torch.zeros(rows, LATENT, dtype=torch.float32)
            for r in range(rows):
                for k in range(TOPK):
                    e = int(ref_ids[r, k].item())
                    w = float(ref_w[r, k].item())
                    h = clamped_relu2_ref(x_fp[r].float() @ w1_fp[e]) * w
                    ref_out[r] += h @ w2_fp[e]

            # Device routing
            logits_tt = ttnn.from_torch(
                logits_fp.view(1, 1, rows, E),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            biases_tt = ttnn.from_torch(
                biases_fp.view(1, 1, 1, E),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            scores_tt = ttnn.sigmoid(logits_tt, memory_config=ttnn.L1_MEMORY_CONFIG)
            keys_tt = ttnn.add(scores_tt, biases_tt, memory_config=ttnn.L1_MEMORY_CONFIG)

            router = NemoChonkTopKRouting(device, num_experts=E, top_k=TOPK, rows=rows, routed_scale=ROUTED_SCALE)
            sel_tt, rw_tt = router.alloc_outputs()
            router.run(keys_tt, scores_tt, sel_tt, rw_tt)
            ttnn.synchronize_device(device)

            sel_host = ttnn.to_torch(sel_tt).reshape(-1).to(torch.int64)
            rw_host = ttnn.to_torch(rw_tt).reshape(rows, -1).float()
            union_count = int(sel_host[-1].item())
            union_ids = sel_host[:union_count].tolist()

            # Check routing exactness
            ref_union = sorted(set(ref_ids.reshape(-1).tolist()))
            ids_match = (union_ids == ref_union)
            w_max_diff = 0.0
            for r in range(rows):
                for k in range(TOPK):
                    e = int(ref_ids[r, k].item())
                    pos = union_ids.index(e)
                    w_max_diff = max(w_max_diff, abs(float(rw_host[r, pos].item()) - float(ref_w[r, k].item())))

            # Device K1 experts
            x_tt = ttnn.from_torch(
                x_fp.view(1, 1, rows, LATENT),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            k1 = NemoChonkBatchedExperts(
                device,
                w1_tt,
                w2_tt,
                latent=LATENT,
                intermediate=INTER,
                num_experts=E,
                top_k=TOPK,
                rows=rows,
                up_splits=2,
                down_splits=1,
            )
            h_buf, out_buf = k1.alloc_buffers()
            k1.run(x_tt, sel_tt, rw_tt, h_buf, out_buf)
            ttnn.synchronize_device(device)

            out_host = ttnn.to_torch(out_buf).reshape(rows, LATENT).float()
            m = metrics(out_host, ref_out)

            # Second run to check zero DRAM allocation on cached program
            mv_before = ttnn._ttnn.device.GetMemoryView(device, ttnn.BufferType.DRAM)
            router.run(keys_tt, scores_tt, sel_tt, rw_tt)
            k1.run(x_tt, sel_tt, rw_tt, h_buf, out_buf)
            ttnn.synchronize_device(device)
            mv_after = ttnn._ttnn.device.GetMemoryView(device, ttnn.BufferType.DRAM)
            dram_delta = int(mv_after.total_bytes_allocated_per_bank) - int(mv_before.total_bytes_allocated_per_bank)

            results["tests"][f"rows_{rows}"] = {
                "union_ids": union_ids,
                "ref_union": ref_union,
                "ids_exact_match": ids_match,
                "routing_w_max_diff": round(w_max_diff, 6),
                "output_metrics": m,
                "repeat_dram_delta": dram_delta,
                "pass": bool(ids_match and w_max_diff < 0.02 and m["pcc"] >= 0.9999 and dram_delta == 0),
            }
            print(f"[K1.1 rows={rows}] ids_match={ids_match} union={union_ids} w_diff={w_max_diff:.6f} "
                  f"PCC={m['pcc']:.7f} max_abs={m['max_abs']:.6f} dram_delta={dram_delta}")

            for t in (logits_tt, biases_tt, scores_tt, keys_tt, sel_tt, rw_tt, x_tt, h_buf, out_buf):
                t.deallocate(True)

        w1_tt.deallocate(True)
        w2_tt.deallocate(True)
        results["all_pass"] = all(v["pass"] for v in results["tests"].values())
        results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    finally:
        signal.alarm(0)
        ttnn.close_device(device)

    out_path = Path("/home/ttuser/work/nemochonk/raw/k1_1_tiny.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {out_path}; all_pass={results['all_pass']} ({results['elapsed_s']}s)")
    if not results["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
