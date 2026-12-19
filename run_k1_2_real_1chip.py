"""Stage K1.2: Single-chip (device 0), 1 MoE layer (layers.5 chip-0 TP=4 shard), REAL dims.

Dims: E=512, top_k=10, latent=768, intermediate=1024, routed_scale=3.16, real MXFP4->BFP8_B weights.
Tests:
  1. Exact routing + output accuracy vs PyTorch FP32 reference for rows in (1, 2, 4)
  2. Traced speed sweep across (up_splits, down_splits) in [(2, 1), (3, 1), (3, 3)] for rows=1
  3. Multi-row traced speed at rows=2, 4 (for Step 4 MTP planning)
Internal deadline: 120s (includes ~25s CPU MXFP4 decode of 512 experts).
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
from nemochonk_ref import WeightStore, decode_mxfp4, sigmoid_bias_topk
from nemochonk_tt.k1_moe import (
    NemoChonkBatchedExperts,
    NemoChonkTopKRouting,
    to_bank_sharded_bfp8,
)

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")


class _Deadline(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Deadline("K1.2 internal 120s deadline reached")


def clamped_relu2_ref(x: torch.Tensor, scale: float = 16.0) -> torch.Tensor:
    y = torch.relu(scale * torch.tanh(x.float() / scale))
    return y * y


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


def load_layer5_chip0_weights():
    t0 = time.perf_counter()
    store = WeightStore(MODEL_DIR)
    p = "layers.5"
    E, LATENT, INTER_LOCAL = 512, 768, 1024
    # In safetensors: w1.weight is [4096, 768] (out, in); chip 0 takes rows [0:1024] -> transposed [768, 1024]
    #                 w2.weight is [768, 4096] (out, in); chip 0 takes cols [0:1024] -> transposed [1024, 768]
    w1_all = torch.empty((E, LATENT, INTER_LOCAL), dtype=torch.float32)
    w2_all = torch.empty((E, INTER_LOCAL, LATENT), dtype=torch.float32)
    for e in range(E):
        raw1 = store.get(f"{p}.experts.{e}.w1.weight")
        w1 = decode_mxfp4(raw1, store.get(f"{p}.experts.{e}.w1.weight_scale")) if raw1.dtype == torch.uint8 else raw1.float()
        w1_all[e] = w1[:INTER_LOCAL, :].t().contiguous()

        raw2 = store.get(f"{p}.experts.{e}.w2.weight")
        w2 = decode_mxfp4(raw2, store.get(f"{p}.experts.{e}.w2.weight_scale")) if raw2.dtype == torch.uint8 else raw2.float()
        w2_all[e] = w2[:, :INTER_LOCAL].t().contiguous()

    gate_w = store.get(f"{p}.gate.weight").float()       # [512, 3072]
    biases = store.get(f"{p}.router_biases").float()     # [512]
    down_proj = store.get(f"{p}.routed_expert_down_proj.weight").float()  # [768, 3072]
    print(f"Decoded 512 layers.5 chip-0 experts in {time.perf_counter() - t0:.2f}s")
    return w1_all, w2_all, gate_w, biases, down_proj


def main():
    t0 = time.perf_counter()
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(120)

    E, TOPK, LATENT, INTER = 512, 10, 768, 1024
    ROUTED_SCALE = 3.16
    w1_fp, w2_fp, gate_w, biases_fp, down_proj = load_layer5_chip0_weights()

    torch.manual_seed(123)
    # Realistic hidden states in [-2, 2]
    h_in_4 = torch.randn(4, 3072, dtype=torch.bfloat16) * 0.5
    latent_4 = (h_in_4.float() @ down_proj.t()).bfloat16()
    logits_4 = (h_in_4.float() @ gate_w.t()).float()

    device = ttnn.open_device(device_id=0, trace_region_size=32 * 1024 * 1024)
    results = {
        "stage": "K1.2",
        "dims": {"E": E, "topk": TOPK, "latent": LATENT, "inter_local": INTER},
        "accuracy": {},
        "speed_traced_us": {},
    }
    try:
        t_up = time.perf_counter()
        w1_tt = to_bank_sharded_bfp8(device, w1_fp, num_experts=E, k_dim=LATENT, n_local=INTER)
        w2_tt = to_bank_sharded_bfp8(device, w2_fp, num_experts=E, k_dim=INTER, n_local=LATENT)
        ttnn.synchronize_device(device)
        print(f"Uploaded bank-shuffled BFP8_B weights in {time.perf_counter() - t_up:.2f}s")

        biases_tt = ttnn.from_torch(
            biases_fp.view(1, 1, 1, E),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

        # 1. Accuracy check for rows in (1, 2, 4)
        for rows in (1, 2, 4):
            x_fp = latent_4[:rows]
            lg_fp = logits_4[:rows]
            ref_ids, ref_w = sigmoid_bias_topk(lg_fp, biases_fp, topk=TOPK, routed_scale=ROUTED_SCALE)
            ref_out = torch.zeros(rows, LATENT, dtype=torch.float32)
            for r in range(rows):
                for k in range(TOPK):
                    e = int(ref_ids[r, k].item())
                    w = float(ref_w[r, k].item())
                    h = clamped_relu2_ref(x_fp[r].float() @ w1_fp[e]) * w
                    ref_out[r] += h @ w2_fp[e]

            lg_tt = ttnn.from_torch(
                lg_fp.view(1, 1, rows, E),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            scores_tt = ttnn.sigmoid(lg_tt, memory_config=ttnn.L1_MEMORY_CONFIG)
            keys_tt = ttnn.add(scores_tt, biases_tt, memory_config=ttnn.L1_MEMORY_CONFIG)
            router = NemoChonkTopKRouting(device, num_experts=E, top_k=TOPK, rows=rows, routed_scale=ROUTED_SCALE)
            sel_tt, rw_tt = router.alloc_outputs()
            router.run(keys_tt, scores_tt, sel_tt, rw_tt)

            x_tt = ttnn.from_torch(
                x_fp.view(1, 1, rows, LATENT),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            k1 = NemoChonkBatchedExperts(
                device, w1_tt, w2_tt, latent=LATENT, intermediate=INTER,
                num_experts=E, top_k=TOPK, rows=rows, up_splits=2, down_splits=1,
            )
            h_buf, out_buf = k1.alloc_buffers()
            k1.run(x_tt, sel_tt, rw_tt, h_buf, out_buf)
            ttnn.synchronize_device(device)

            sel_host = ttnn.to_torch(sel_tt).reshape(-1).to(torch.int64)
            union_count = int(sel_host[-1].item())
            union_ids = sel_host[:union_count].tolist()
            ref_union = sorted(set(ref_ids.reshape(-1).tolist()))
            ids_match = (union_ids == ref_union)

            out_host = ttnn.to_torch(out_buf).reshape(rows, LATENT).float()
            m = metrics(out_host, ref_out)
            results["accuracy"][f"rows_{rows}"] = {
                "union_count": union_count,
                "ids_exact_match": ids_match,
                "metrics": m,
                "pass": bool(ids_match and m["pcc"] >= 0.9999),
            }
            print(f"[K1.2 acc rows={rows}] union_count={union_count} ids_match={ids_match} "
                  f"PCC={m['pcc']:.7f} max_abs={m['max_abs']:.6f} mean_abs={m['mean_abs']:.6f}")

            for t in (lg_tt, scores_tt, keys_tt, sel_tt, rw_tt, x_tt, h_buf, out_buf):
                t.deallocate(True)

        # 2. Traced speed benchmark across (rows, up_splits, down_splits)
        configs = [(1, 2, 1), (1, 3, 1), (1, 3, 3), (2, 3, 1), (4, 3, 1)]
        for rows, up_s, dn_s in configs:
            lg_tt = ttnn.from_torch(
                logits_4[:rows].view(1, 1, rows, E),
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            x_tt = ttnn.from_torch(
                latent_4[:rows].view(1, 1, rows, LATENT),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            scores_tt = ttnn.empty([1, 1, rows, E], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
            keys_tt = ttnn.empty([1, 1, rows, E], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
            router = NemoChonkTopKRouting(device, num_experts=E, top_k=TOPK, rows=rows, routed_scale=ROUTED_SCALE)
            sel_tt, rw_tt = router.alloc_outputs()
            k1 = NemoChonkBatchedExperts(
                device, w1_tt, w2_tt, latent=LATENT, intermediate=INTER,
                num_experts=E, top_k=TOPK, rows=rows, up_splits=up_s, down_splits=dn_s,
            )
            h_buf, out_buf = k1.alloc_buffers()

            def _step():
                ttnn.sigmoid(lg_tt, output_tensor=scores_tt)
                ttnn.add(scores_tt, biases_tt, output_tensor=keys_tt)
                router.run(keys_tt, scores_tt, sel_tt, rw_tt)
                k1.run(x_tt, sel_tt, rw_tt, h_buf, out_buf)

            # Warm compile before trace capture
            _step()
            ttnn.synchronize_device(device)

            tid = ttnn.begin_trace_capture(device, cq_id=0)
            try:
                _step()
            finally:
                ttnn.end_trace_capture(device, tid, cq_id=0)
            ttnn.synchronize_device(device)

            # Measure 100 traced iterations
            N_ITERS = 100
            for _ in range(10):
                ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)

            ts = time.perf_counter()
            for _ in range(N_ITERS):
                ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)
            us = (time.perf_counter() - ts) * 1e6 / N_ITERS

            sel_host = ttnn.to_torch(sel_tt).reshape(-1).to(torch.int64)
            ucnt = int(sel_host[-1].item())
            bytes_read = ucnt * (LATENT * INTER + INTER * LATENT) * (1088 / 1024)
            gb_s = (bytes_read / 1e9) / (us / 1e6)
            key = f"r{rows}_u{up_s}_d{dn_s}"
            results["speed_traced_us"][key] = {
                "us_per_layer": round(us, 2),
                "union_experts": ucnt,
                "bytes_read_mb": round(bytes_read / 1e6, 2),
                "achieved_gb_s": round(gb_s, 1),
                "proj_28_layers_ms": round(us * 28 / 1000.0, 2),
            }
            print(f"[K1.2 speed {key}] {us:.1f} us/layer ({us*28/1000:.2f} ms/28L), "
                  f"union={ucnt}, {gb_s:.1f} GB/s")

            ttnn.release_trace(device, tid)
            for t in (lg_tt, x_tt, scores_tt, keys_tt, sel_tt, rw_tt, h_buf, out_buf):
                t.deallocate(True)

        biases_tt.deallocate(True)
        w1_tt.deallocate(True)
        w2_tt.deallocate(True)
        results["all_pass"] = all(v["pass"] for v in results["accuracy"].values())
        results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    finally:
        signal.alarm(0)
        ttnn.close_device(device)

    out_path = Path("/home/ttuser/work/nemochonk/raw/k1_2_real_1chip.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {out_path}; all_pass={results['all_pass']} ({results['elapsed_s']}s)")
    if not results["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
