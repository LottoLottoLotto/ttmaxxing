#!/usr/bin/env python3
"""1-chip pre-flight for full device-side grouped_pack -> NemoChonkGroupedExperts -> grouped_combine."""
import json, signal, sys, time
from pathlib import Path
import torch, ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import sigmoid_bias_topk
from nemochonk_tt.grouped_experts import (
    NemoChonkGroupedExperts,
    build_group_metadata_cpu,
    grouped_combine,
    grouped_pack,
)
from nemochonk_tt.k1_moe import to_bank_sharded_bfp8


def clamped_relu2(x):
    return torch.relu(16.0 * torch.tanh(x / 16.0)).pow(2)


def pcc(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def main():
    signal.alarm(90)
    dev = ttnn.open_device(device_id=0, trace_region_size=32 * 1024 * 1024)
    try:
        torch.manual_seed(42)
        E, K, L, I, C = 512, 10, 768, 1024, 512
        w1 = torch.randn(E, L, I, dtype=torch.bfloat16) * 0.02
        w2 = torch.randn(E, I, L, dtype=torch.bfloat16) * 0.02
        w1_bank = to_bank_sharded_bfp8(dev, w1, num_experts=E, k_dim=L, n_local=I)
        w2_bank = to_bank_sharded_bfp8(dev, w2, num_experts=E, k_dim=I, n_local=L)
        ge = NemoChonkGroupedExperts(dev, w1_bank, w2_bank, latent=L, intermediate=I, num_experts=E, splits=4)

        logits = torch.randn(C, E, dtype=torch.float32) * 0.5
        biases = torch.randn(E, dtype=torch.float32) * 0.1
        z = torch.randn(C, L, dtype=torch.bfloat16) * 0.2
        tk_ids, tk_w = sigmoid_bias_topk(logits, biases, topk=K, routed_scale=3.16)

        t_meta0 = time.perf_counter()
        meta_h, gmap_h, inv_h, G = build_group_metadata_cpu(tk_ids, tk_w, E)
        meta_ms = (time.perf_counter() - t_meta0) * 1000

        z_tt = ttnn.from_torch(z.reshape(1, 1, C, L), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        meta_tt = ttnn.from_torch(meta_h, device=dev, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        gmap_tt = ttnn.from_torch(gmap_h, device=dev, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        inv_tt = ttnn.from_torch(inv_h, device=dev, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

        def run_full():
            xp, rp = grouped_pack(z_tt, gmap_tt, meta_tt, G)
            h = ttnn.empty([1, 1, G * 32, I], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            y = ttnn.empty([1, 1, G * 32, L], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ge.run(xp, rp, meta_tt, h, y)
            xp.deallocate(True); rp.deallocate(True); h.deallocate(True)
            out = grouped_combine(y, inv_tt, selected=K)
            y.deallocate(True)
            return out

        out_tt = run_full()
        ttnn.synchronize_device(dev)
        out_got = ttnn.to_torch(out_tt)[0, 0, :C, :].float()
        out_tt.deallocate(True)

        t0 = time.perf_counter()
        for _ in range(5):
            o = run_full()
            o.deallocate(True)
        ttnn.synchronize_device(dev)
        dev_ms = (time.perf_counter() - t0) * 1000 / 5.0

        out_ref = torch.zeros(C, L, dtype=torch.float32)
        for e_id in range(E):
            ti, ki = torch.where(tk_ids == e_id)
            if ti.numel() == 0:
                continue
            h = z[ti].float() @ w1[e_id].float()
            a = clamped_relu2(h) * tk_w[ti, ki].unsqueeze(-1)
            out_ref.index_add_(0, ti, a @ w2[e_id].float())

        p = pcc(out_got, out_ref)
        ma = float((out_got - out_ref).abs().max().item())
        print(f"[Full Pack+GE+Combine C=512 G={G}] PCC={p:.6f} max_abs={ma:.5f} meta={meta_ms:.2f}ms dev={dev_ms:.2f}ms", flush=True)
        assert p > 0.999
        for t in (z_tt, meta_tt, gmap_tt, inv_tt, w1_bank, w2_bank):
            t.deallocate(True)
    finally:
        ttnn.close_device(dev)
    print("S3 PACK+GE+COMBINE PREFLIGHT PASS", flush=True)


if __name__ == "__main__":
    main()
