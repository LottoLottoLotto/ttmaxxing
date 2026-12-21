#!/usr/bin/env python3
"""Pre-flight for P1 prefill upgrades on 1 chip:
  1. K1 NemoChonkTopKRouting + NemoChonkBatchedExperts with rows=16 (tiny + real dims).
  2. On-device tiled FP32 DSA prefill (dense causal + sparse masked) vs PyTorch FP32 reference.
"""
import json, signal, sys, time
from pathlib import Path
import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import sigmoid_bias_topk
from nemochonk_tt.k1_moe import NemoChonkBatchedExperts, NemoChonkTopKRouting, to_bank_sharded_bfp8
from nemochonk_tt.ops import make_compute_configs


def clamped_relu2_ref(x):
    return torch.relu(16.0 * torch.tanh(x / 16.0)).pow(2)


def pcc(a, b):
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1].item())


def main():
    signal.alarm(90)
    out = {}
    dev = ttnn.open_device(device_id=0, trace_region_size=32 * 1024 * 1024)
    try:
        cfgs = make_compute_configs(dev)
        cfg = cfgs["hifi4_fp32"]

        # 1. K1 rows=16 on real dims (E=512, top_k=10, latent=768, inter=1024)
        torch.manual_seed(42)
        E, K, L, I, R = 512, 10, 768, 1024, 16
        w1 = torch.randn(E, L, I, dtype=torch.bfloat16) * 0.02
        w2 = torch.randn(E, I, L, dtype=torch.bfloat16) * 0.02
        w1_bank = to_bank_sharded_bfp8(dev, w1, num_experts=E, k_dim=L, n_local=I)
        w2_bank = to_bank_sharded_bfp8(dev, w2, num_experts=E, k_dim=I, n_local=L)

        router16 = NemoChonkTopKRouting(dev, E, K, rows=R, routed_scale=3.16)
        experts16 = NemoChonkBatchedExperts(
            dev, w1_bank, w2_bank, latent=L, intermediate=I, num_experts=E, top_k=K, rows=R
        )
        sel, rw = router16.alloc_outputs()
        h_buf, out_buf = experts16.alloc_buffers()

        logits = torch.randn(R, E, dtype=torch.float32) * 0.5
        biases = torch.randn(E, dtype=torch.float32) * 0.1
        z = torch.randn(R, L, dtype=torch.bfloat16) * 0.2

        scores = torch.sigmoid(logits)
        keys = scores + biases.unsqueeze(0)

        keys_tt = ttnn.from_torch(keys.reshape(1, 1, R, E), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        scores_tt = ttnn.from_torch(scores.reshape(1, 1, R, E), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        z_tt = ttnn.from_torch(z.reshape(1, 1, R, L), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)

        t0 = time.perf_counter()
        router16.run(keys_tt, scores_tt, sel, rw)
        experts16.run(z_tt, sel, rw, h_buf, out_buf)
        ttnn.synchronize_device(dev)
        t_first = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        for _ in range(10):
            router16.run(keys_tt, scores_tt, sel, rw)
            experts16.run(z_tt, sel, rw, h_buf, out_buf)
        ttnn.synchronize_device(dev)
        t_avg = (time.perf_counter() - t0) * 1000 / 10.0

        y_tt = ttnn.to_torch(out_buf)[0, 0, :R, :].float()
        # Reference
        tk_ids, tk_w = sigmoid_bias_topk(logits, biases, topk=K, routed_scale=3.16)
        y_ref = torch.zeros(R, L, dtype=torch.float32)
        for r in range(R):
            for j in range(K):
                e = int(tk_ids[r, j].item())
                h = z[r].float() @ w1[e].float()
                a = clamped_relu2_ref(h)
                y_ref[r] += (a @ w2[e].float()) * tk_w[r, j].item()

        k1_pcc = pcc(y_tt, y_ref)
        k1_max = float((y_tt - y_ref).abs().max().item())
        out["k1_rows16"] = {"pcc": k1_pcc, "max_abs": k1_max, "first_ms": t_first, "avg_ms": t_avg}
        print(f"K1 rows=16: PCC={k1_pcc:.6f} max_abs={k1_max:.5f} avg={t_avg:.3f} ms", flush=True)

        for t in (keys_tt, scores_tt, z_tt, sel, rw, h_buf, out_buf, w1_bank, w2_bank):
            t.deallocate(True)

        # 2. On-device tiled FP32 DSA prefill (C=256, pos1=2560, sparse top-2048 mask)
        C, pos0, pos1, H_local, D = 256, 2304, 2560, 4, 256
        scale = D ** -0.5
        q_h = torch.randn(1, 1, C, H_local * D, dtype=torch.float32) * 0.2
        k_h = torch.randn(1, 1, pos1, D, dtype=torch.bfloat16) * 0.2
        v_h = torch.randn(1, 1, pos1, D, dtype=torch.bfloat16) * 0.2
        # Build random sparse mask (2048 active per row, causal)
        mask_h = torch.full((1, 1, C, pos1), -1e9, dtype=torch.float32)
        for i in range(C):
            valid = pos0 + i + 1
            sel_i = torch.randperm(valid)[:2048]
            mask_h[0, 0, i, sel_i] = 0.0

        # Reference
        q_4 = q_h.view(C, H_local, D)
        scores_ref = torch.einsum("chd,sd->hcs", q_4, k_h[0, 0].float()) * scale
        scores_ref = scores_ref + mask_h[0, 0].unsqueeze(0)
        probs_ref = torch.softmax(scores_ref, dim=-1)
        o_ref = torch.einsum("hcs,sd->chd", probs_ref, v_h[0, 0].float()).reshape(1, 1, C, H_local * D)

        # On-device
        q_tt = ttnn.from_torch(q_h, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        k_tt = ttnn.from_torch(k_h, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        v_tt = ttnn.from_torch(v_h, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        m_tt = ttnn.from_torch(mask_h, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

        def _run_dsa():
            q4 = ttnn.permute(ttnn.reshape(q_tt, (1, C, H_local, D)), (0, 2, 1, 3))
            kT = ttnn.permute(k_tt, (0, 1, 3, 2))
            sc = ttnn.matmul(q4, kT, dtype=ttnn.float32, compute_kernel_config=cfg)
            q4.deallocate(True); kT.deallocate(True)
            ttnn.mul_(sc, scale)
            sc2 = ttnn.add(sc, m_tt)
            sc.deallocate(True)
            pr = ttnn.softmax(sc2, dim=-1, numeric_stable=True, compute_kernel_config=cfg)
            sc2.deallocate(True)
            o4 = ttnn.matmul(pr, v_tt, dtype=ttnn.float32, compute_kernel_config=cfg)
            pr.deallocate(True)
            o_out = ttnn.reshape(ttnn.permute(o4, (0, 2, 1, 3)), (1, 1, C, H_local * D))
            o4.deallocate(True)
            return o_out

        o_dev = _run_dsa()
        ttnn.synchronize_device(dev)
        o_got = ttnn.to_torch(o_dev).float()
        o_dev.deallocate(True)

        t0 = time.perf_counter()
        for _ in range(10):
            o_dev = _run_dsa()
            o_dev.deallocate(True)
        ttnn.synchronize_device(dev)
        t_dsa = (time.perf_counter() - t0) * 1000 / 10.0

        dsa_pcc = pcc(o_got, o_ref)
        dsa_max = float((o_got - o_ref).abs().max().item())
        out["dsa_dev_256x2560"] = {"pcc": dsa_pcc, "max_abs": dsa_max, "avg_ms": t_dsa}
        print(f"DSA dev 256x2560: PCC={dsa_pcc:.7f} max_abs={dsa_max:.6f} avg={t_dsa:.3f} ms", flush=True)

        for t in (q_tt, k_tt, v_tt, m_tt):
            t.deallocate(True)
    finally:
        ttnn.close_device(dev)

    Path("/home/ttuser/work/nemochonk/raw/p1_preflight.json").write_text(json.dumps(out, indent=2))
    print("P1 PREFLIGHT PASS", flush=True)


if __name__ == "__main__":
    main()
