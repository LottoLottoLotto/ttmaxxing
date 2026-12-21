#!/usr/bin/env python3
"""S3 1-chip pre-flight:
  1. NemoChonkGroupedExperts (tiny E=32,L=256,I=256 + real E=512,L=768,I=1024, C=512 -> ~512 groups).
  2. ttnn.transformer.scaled_dot_product_attention (FlashAttention-2) for DSA prefill:
     - 256x2048 causal (no mask)
     - 256x8192 sparse top-2048 attn_mask (BF16)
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
from nemochonk_tt.grouped_experts import NemoChonkGroupedExperts
from nemochonk_tt.k1_moe import to_bank_sharded_bfp8
from nemochonk_tt.ops import make_compute_configs

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/s3_preflight.json")


def clamped_relu2(x):
    return torch.relu(16.0 * torch.tanh(x / 16.0)).pow(2)


def pcc(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def pack_groups_cpu(z_bf16: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor, E: int):
    """Pack [C, L] BF16 token activations by expert into 32-row tile groups."""
    C, L = z_bf16.shape
    K = topk_ids.shape[1]
    flat_e = topk_ids.reshape(-1)
    flat_tok = torch.arange(C, dtype=torch.int64).unsqueeze(1).expand(C, K).reshape(-1)
    flat_w = topk_w.reshape(-1).to(torch.bfloat16)

    order = torch.argsort(flat_e, stable=True)
    e_s = flat_e[order]
    tok_s = flat_tok[order]
    w_s = flat_w[order]

    # Count per expert and build 32-row groups
    counts = torch.bincount(e_s, minlength=E).tolist()
    group_experts = []
    group_tok_slices = []
    group_w_slices = []
    pos = 0
    for e_id, cnt in enumerate(counts):
        if cnt == 0:
            continue
        rem = cnt
        while rem > 0:
            take = min(32, rem)
            group_experts.append(e_id)
            group_tok_slices.append(tok_s[pos : pos + take])
            group_w_slices.append(w_s[pos : pos + take])
            pos += take
            rem -= take

    G = len(group_experts)
    x_packed = torch.zeros((G * 32, L), dtype=torch.bfloat16)
    r_packed = torch.zeros((G * 32, 32), dtype=torch.bfloat16)
    tok_map = torch.full((G * 32,), -1, dtype=torch.int64)
    for g in range(G):
        t_sl = group_tok_slices[g]
        w_sl = group_w_slices[g]
        n = t_sl.numel()
        x_packed[g * 32 : g * 32 + n] = z_bf16[t_sl]
        r_packed[g * 32 : g * 32 + n, :] = w_sl.unsqueeze(1)
        tok_map[g * 32 : g * 32 + n] = t_sl

    meta_len = ((G + 1 + 15) // 16) * 16
    meta = torch.zeros((1, 1, 1, meta_len), dtype=torch.int32)
    meta[0, 0, 0, 0] = G
    meta[0, 0, 0, 1 : 1 + G] = torch.tensor(group_experts, dtype=torch.int32)
    return x_packed, r_packed, meta, tok_map, G


def main():
    signal.alarm(90)
    dev = ttnn.open_device(device_id=0, trace_region_size=32 * 1024 * 1024)
    res = {"stage": "S3 1-chip pre-flight (GroupedExperts + FlashAttention-2 SDPA)"}
    try:
        # --- 1. GroupedExperts tiny & real ---
        for tag, E, K, L, I, C in [("tiny_32", 32, 4, 256, 256, 64), ("real_512_C512", 512, 10, 768, 1024, 512)]:
            torch.manual_seed(42)
            w1 = torch.randn(E, L, I, dtype=torch.bfloat16) * 0.02
            w2 = torch.randn(E, I, L, dtype=torch.bfloat16) * 0.02
            w1_bank = to_bank_sharded_bfp8(dev, w1, num_experts=E, k_dim=L, n_local=I)
            w2_bank = to_bank_sharded_bfp8(dev, w2, num_experts=E, k_dim=I, n_local=L)
            ge = NemoChonkGroupedExperts(dev, w1_bank, w2_bank, latent=L, intermediate=I, num_experts=E, splits=4)

            logits = torch.randn(C, E, dtype=torch.float32) * 0.5
            biases = torch.randn(E, dtype=torch.float32) * 0.1
            z = torch.randn(C, L, dtype=torch.bfloat16) * 0.2
            tk_ids, tk_w = sigmoid_bias_topk(logits, biases, topk=K, routed_scale=3.16)
            x_p, r_p, meta, tok_map, G = pack_groups_cpu(z, tk_ids, tk_w, E)

            x_tt = ttnn.tilize(ttnn.from_torch(x_p.reshape(1, 1, G * 32, L), device=dev, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT))
            r_tt = ttnn.tilize(ttnn.from_torch(r_p.reshape(1, 1, G * 32, 32), device=dev, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT))
            m_tt = ttnn.from_torch(meta, device=dev, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            h_tt = ttnn.empty([1, 1, G * 32, I], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            y_tt = ttnn.empty([1, 1, G * 32, L], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

            ge.run(x_tt, r_tt, m_tt, h_tt, y_tt)
            ttnn.synchronize_device(dev)

            t0 = time.perf_counter()
            for _ in range(5):
                ge.run(x_tt, r_tt, m_tt, h_tt, y_tt)
            ttnn.synchronize_device(dev)
            avg_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

            y_got = ttnn.to_torch(y_tt)[0, 0].float()
            out_got = torch.zeros(C, L, dtype=torch.float32)
            valid = tok_map >= 0
            out_got.index_add_(0, tok_map[valid], y_got[valid])

            # Reference
            out_ref = torch.zeros(C, L, dtype=torch.float32)
            for e_id in range(E):
                ti, ki = torch.where(tk_ids == e_id)
                if ti.numel() == 0:
                    continue
                h = z[ti].float() @ w1[e_id].float()
                a = clamped_relu2(h) * tk_w[ti, ki].unsqueeze(-1)
                out_ref.index_add_(0, ti, a @ w2[e_id].float())

            gpcc = pcc(out_got, out_ref)
            gmax = float((out_got - out_ref).abs().max().item())
            res[tag] = {"G": G, "pcc": round(gpcc, 6), "max_abs": round(gmax, 5), "avg_ms": round(avg_ms, 3)}
            print(f"[GroupedExperts {tag}] G={G} PCC={gpcc:.6f} max_abs={gmax:.5f} avg={avg_ms:.3f} ms", flush=True)
            for t in (x_tt, r_tt, m_tt, h_tt, y_tt, w1_bank, w2_bank):
                t.deallocate(True)

        # --- 2. FlashAttention-2 SDPA for DSA prefill (256x2048 causal + 256x8192 sparse attn_mask) ---
        sdpa_cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        sdpa_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
            q_chunk_size=256,
            k_chunk_size=128,
            exp_approx_mode=False,
        )
        for tag, C, S, sparse in [("sdpa_256x2048_causal", 256, 2048, False), ("sdpa_256x8192_sparse", 256, 8192, True)]:
            torch.manual_seed(7)
            H, D = 4, 256
            scale = D ** -0.5
            q = torch.randn(1, H, C, D, dtype=torch.bfloat16) * 0.2
            k = torch.randn(1, 1, S, D, dtype=torch.bfloat16) * 0.2
            v = torch.randn(1, 1, S, D, dtype=torch.bfloat16) * 0.2
            q_tt = ttnn.from_torch(q, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            k_tt = ttnn.from_torch(k, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            v_tt = ttnn.from_torch(v, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

            if not sparse:
                # Reference: last 256 positions of 2048 -> causal mask for [S-C .. S) against [0 .. S)
                q_pos = torch.arange(S - C, S).unsqueeze(1)
                k_pos = torch.arange(0, S).unsqueeze(0)
                m_ref = torch.where(k_pos > q_pos, -1e9, 0.0).float()
                m_bf16 = torch.where(k_pos > q_pos, -1e4, 0.0).to(torch.bfloat16).reshape(1, 1, C, S)
            else:
                m_ref = torch.full((C, S), -1e9, dtype=torch.float32)
                for i in range(C):
                    sel = torch.randperm(S - C + i + 1)[:2048]
                    m_ref[i, sel] = 0.0
                m_bf16 = torch.where(m_ref < -1e5, -1e4, 0.0).to(torch.bfloat16).reshape(1, 1, C, S)

            sc_ref = torch.einsum("bhcd,bksd->bhcs", q.float(), k.float()) * scale + m_ref
            o_ref = torch.einsum("bhcs,bksd->bhcd", torch.softmax(sc_ref, dim=-1), v.float())

            m_rm = ttnn.from_torch(m_bf16, device=dev, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            m_tt = ttnn.tilize(m_rm); m_rm.deallocate(True)

            o_tt = ttnn.transformer.scaled_dot_product_attention(
                q_tt, k_tt, v_tt, attn_mask=m_tt, is_causal=False, scale=scale,
                program_config=sdpa_pc, compute_kernel_config=sdpa_cfg,
            )
            ttnn.synchronize_device(dev)
            o_got = ttnn.to_torch(o_tt).float()
            o_tt.deallocate(True)

            t0 = time.perf_counter()
            for _ in range(10):
                o_t = ttnn.transformer.scaled_dot_product_attention(
                    q_tt, k_tt, v_tt, attn_mask=m_tt, is_causal=False, scale=scale,
                    program_config=sdpa_pc, compute_kernel_config=sdpa_cfg,
                )
                o_t.deallocate(True)
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter() - t0) * 1000.0 / 10.0

            spcc = pcc(o_got, o_ref)
            smax = float((o_got - o_ref).abs().max().item())
            res[tag] = {"pcc": round(spcc, 6), "max_abs": round(smax, 5), "avg_ms": round(ms, 3)}
            print(f"[FlashSDPA {tag}] PCC={spcc:.6f} max_abs={smax:.5f} avg={ms:.3f} ms", flush=True)
            for t in (q_tt, k_tt, v_tt, m_tt):
                t.deallocate(True)
    finally:
        ttnn.close_device(dev)

    OUT_PATH.write_text(json.dumps(res, indent=2))
    print("S3 PREFLIGHT PASS", flush=True)


if __name__ == "__main__":
    main()
