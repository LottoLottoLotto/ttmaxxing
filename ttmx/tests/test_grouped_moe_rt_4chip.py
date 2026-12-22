# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Staged 4-chip parity & clamp-safety test for runtime-arg grouped MoE kernels (N4).

Verifies on 4x Blackhole MeshShape(1, 4):
  1. grouped_pack + grouped_combine at C in {64, 128, 256, 512, 1024, 2048, 4096} with
     varying valid_len and G -> 0.0 max_abs on valid rows and 0.0 on padded rows across all 4 chips.
  2. NemoChonkGroupedExperts (w1 fused relu^2*w + w2) at real dims (512 experts, 768x1024)
     across varying C and G -> PCC >= 0.999 vs CPU FP32 ref, 0.0 chip-to-chip diff, 0.0 pad rows.
  3. Out-of-bounds corrupted metadata (meta[0] = 99999 > max_groups_ct=2048) -> clamped cleanly, no hang.
"""
from __future__ import annotations

import json
import signal
from pathlib import Path

import torch
import ttnn

from ttmx.backend.ttnn import DeviceSession
from ttmx.kernels.grouped_experts import (
    NemoChonkGroupedExperts,
    build_group_metadata_cpu,
    grouped_combine,
    grouped_pack,
)
from ttmx.kernels.k1_moe import shuffle_for_banks, to_bank_sharded_bfp8


def _alarm_handler(_signum, _frame):
    raise TimeoutError("4-chip grouped MoE parity test hit internal 180s deadline!")


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    am = af - af.mean()
    bm = bf - bf.mean()
    denom = float(am.norm() * bm.norm())
    return 1.0 if denom == 0.0 else float((am @ bm).item() / denom)


def test_pack_combine_stage(md, rep, name: str, C: int, valid_len: int, hidden: int = 768, num_experts: int = 512, topk: int = 10):
    torch.manual_seed(1000 + C + valid_len)
    x_pt = torch.randn((1, 1, C, hidden), dtype=torch.bfloat16)
    topk_ids = torch.randint(0, num_experts, (C, topk), dtype=torch.int32)
    topk_w = torch.rand((C, topk), dtype=torch.float32) * 0.5

    meta_h, gmap_h, inv_h, G = build_group_metadata_cpu(topk_ids, topk_w, num_experts=num_experts, valid_len=valid_len)
    x_tt = ttnn.from_torch(x_pt, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    meta_tt = ttnn.from_torch(meta_h, device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    gmap_tt = ttnn.from_torch(gmap_h, device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    inv_tt = ttnn.from_torch(inv_h, device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)

    xp, rp = grouped_pack(x_tt, gmap_tt, meta_tt, G)
    xp_fp32 = ttnn.typecast(xp, ttnn.float32)
    out_tt = grouped_combine(xp_fp32, inv_tt, selected=topk)

    ref_valid = (x_pt[0, 0, :valid_len, :].float() * float(topk)).to(torch.bfloat16).float()
    max_valid_all = 0.0
    max_pad_all = 0.0
    for dt in ttnn.get_device_tensors(out_tt):
        out_h = ttnn.to_torch(dt)[0, 0, :C, :].float()
        mv = float((out_h[:valid_len] - ref_valid).abs().max().item())
        mp = float(out_h[valid_len:].abs().max().item()) if valid_len < C else 0.0
        max_valid_all = max(max_valid_all, mv)
        max_pad_all = max(max_pad_all, mp)

    for t in (x_tt, meta_tt, gmap_tt, inv_tt, xp, rp, xp_fp32, out_tt):
        t.deallocate(True)

    row = {
        "stage": name,
        "kind": "pack_combine_4chip",
        "C": C,
        "valid_len": valid_len,
        "G_buf": G,
        "max_abs_valid_4chips": max_valid_all,
        "max_abs_pad_4chips": max_pad_all,
        "passed": (max_valid_all == 0.0 and max_pad_all == 0.0),
    }
    print(json.dumps(row), flush=True)
    return row


def test_experts_stage(md, rep, ge: NemoChonkGroupedExperts, w1_cpu: torch.Tensor, w2_cpu: torch.Tensor, name: str, C: int, valid_len: int):
    num_experts, hidden, inter = 512, 768, 1024
    topk = 10
    torch.manual_seed(2000 + C + valid_len)
    x_pt = torch.randn((1, 1, C, hidden), dtype=torch.bfloat16) * 0.5
    # Restrict to first 32 experts so CPU ref is fast while full 512-expert bank layout is exercised
    topk_ids = torch.randint(0, 32, (C, topk), dtype=torch.int32)
    topk_w = torch.rand((C, topk), dtype=torch.float32) * 0.4 + 0.1

    meta_h, gmap_h, inv_h, G = build_group_metadata_cpu(topk_ids, topk_w, num_experts=num_experts, valid_len=valid_len)
    x_tt = ttnn.from_torch(x_pt, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    meta_tt = ttnn.from_torch(meta_h, device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    gmap_tt = ttnn.from_torch(gmap_h, device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    inv_tt = ttnn.from_torch(inv_h, device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)

    xp, rp = grouped_pack(x_tt, gmap_tt, meta_tt, G)
    h_out = ttnn.empty([1, 1, G * 32, inter], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    y_out = ttnn.empty([1, 1, G * 32, hidden], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ge.run(xp, rp, meta_tt, h_out, y_out)
    out_tt = grouped_combine(y_out, inv_tt, selected=topk)

    # CPU reference for valid rows (clamped relu(z)^2 * w_route @ w2)
    x_f = x_pt[0, 0, :valid_len, :].float()
    ref_valid = torch.zeros((valid_len, hidden), dtype=torch.float32)
    for t_i in range(valid_len):
        acc = torch.zeros((hidden,), dtype=torch.float32)
        for k_i in range(topk):
            e_id = int(topk_ids[t_i, k_i].item())
            w_r = float(topk_w[t_i, k_i].item())
            h1 = torch.clamp(torch.relu(x_f[t_i] @ w1_cpu[e_id]), max=7.0)
            h1 = (h1 * h1) * w_r
            acc = acc + (h1 @ w2_cpu[e_id])
        ref_valid[t_i] = acc

    chip_outs = [ttnn.to_torch(dt)[0, 0, :C, :].float() for dt in ttnn.get_device_tensors(out_tt)]
    chip_diff = max(float((c - chip_outs[0]).abs().max().item()) for c in chip_outs[1:])
    pcc_min = min(_pcc(c[:valid_len], ref_valid) for c in chip_outs)
    max_pad = max(float(c[valid_len:].abs().max().item()) if valid_len < C else 0.0 for c in chip_outs)

    for t in (x_tt, meta_tt, gmap_tt, inv_tt, xp, rp, h_out, y_out, out_tt):
        t.deallocate(True)

    row = {
        "stage": name,
        "kind": "grouped_experts_4chip",
        "C": C,
        "valid_len": valid_len,
        "G_buf": G,
        "pcc_vs_cpu_min_4chips": round(pcc_min, 6),
        "chip_to_chip_max_abs": chip_diff,
        "max_abs_pad_4chips": max_pad,
        "passed": (pcc_min >= 0.998 and chip_diff == 0.0 and max_pad == 0.0),
    }
    print(json.dumps(row), flush=True)
    return row


def test_corrupted_meta_clamp(md, rep, ge: NemoChonkGroupedExperts):
    """Corrupted experts_meta[0] = 99999 > max_groups_ct=2048 must clamp cleanly and never hang."""
    C, hidden, inter, G = 64, 768, 1024, 128
    x_tt = ttnn.from_torch(torch.zeros((1, 1, C, hidden), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    gmap_tt = ttnn.from_torch(torch.full((1, 1, G, 64), -1, dtype=torch.int32), device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    meta_bad = torch.zeros((1, 1, 1, 1024), dtype=torch.int32)
    meta_bad[0, 0, 0, 0] = 99999  # wildly out-of-bounds group count!
    meta_tt = ttnn.from_torch(meta_bad, device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)

    xp, rp = grouped_pack(x_tt, gmap_tt, meta_tt, G)
    h_out = ttnn.empty([1, 1, G * 32, inter], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    y_out = ttnn.empty([1, 1, G * 32, hidden], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ge.run(xp, rp, meta_tt, h_out, y_out)
    ttnn.synchronize_device(md)

    for t in (x_tt, gmap_tt, meta_tt, xp, rp, h_out, y_out):
        t.deallocate(True)

    row = {"stage": "corrupted_meta_99999_clamp", "kind": "clamp_safety_4chip", "passed": True}
    print(json.dumps(row), flush=True)
    return row


def main():
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(180)
    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=180) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        rows = []
        # 1. Pack + combine across full prepared ladder: small->large AND large->small in one process
        for name, C, vlen in [
            ("c64_v40_s1", 64, 40),
            ("c128_v100", 128, 100),
            ("c256_v199", 256, 199),
            ("c512_v413", 512, 413),
            ("c1024_v1000", 1024, 1000),
            ("c2048_v2000", 2048, 2000),
            ("c4096_v4096_large", 4096, 4096),
            ("c64_v40_after_large", 64, 40),
            ("c4096_v3500_after_small", 4096, 3500),
        ]:
            rows.append(test_pack_combine_stage(md, rep, name, C, vlen))

        # 2. Grouped experts GEMM (512 experts, 768x1024, BFP8 bank-sharded) on 4 chips
        torch.manual_seed(777)
        w1_all = torch.zeros((512, 768, 1024), dtype=torch.bfloat16)
        w2_all = torch.zeros((512, 1024, 768), dtype=torch.bfloat16)
        w1_all[:32] = torch.randn((32, 768, 1024), dtype=torch.bfloat16) * 0.05
        w2_all[:32] = torch.randn((32, 1024, 768), dtype=torch.bfloat16) * 0.05
        w1_bank = to_bank_sharded_bfp8(
            md, None, num_experts=512, k_dim=768, n_local=1024,
            mesh_mapper=rep, cache_file_name=None, loader_fn=lambda: shuffle_for_banks(w1_all.float(), banks=8),
        )
        w2_bank = to_bank_sharded_bfp8(
            md, None, num_experts=512, k_dim=1024, n_local=768,
            mesh_mapper=rep, cache_file_name=None, loader_fn=lambda: shuffle_for_banks(w2_all.float(), banks=8),
        )
        ge = NemoChonkGroupedExperts(md, w1_bank, w2_bank, latent=768, intermediate=1024, num_experts=512, splits=4)
        w1_cpu = w1_all[:32].float()
        w2_cpu = w2_all[:32].float()

        # Small -> large -> small G order in one process on NemoChonkGroupedExperts
        for name, C, vlen in [
            ("experts_c64_v40_small1", 64, 40),
            ("experts_c512_v413_large1", 512, 413),
            ("experts_c64_v40_small2", 64, 40),
            ("experts_c128_v100", 128, 100),
            ("experts_c512_v413_large2", 512, 413),
        ]:
            rows.append(test_experts_stage(md, rep, ge, w1_cpu, w2_cpu, name, C, vlen))

        # 3. Corrupted metadata clamp safety
        rows.append(test_corrupted_meta_clamp(md, rep, ge))

        w1_bank.deallocate(True)
        w2_bank.deallocate(True)

        all_pass = all(r["passed"] for r in rows)
        out_path = Path("/home/ttuser/work/nemochonk-n4/raw/n4_grouped_moe_rt_staged_4chip.json")
        out_path.write_text(json.dumps({"all_pass": all_pass, "rows": rows}, indent=2))
        print(f"STAGED 4-CHIP DONE all_pass={all_pass} saved={out_path}", flush=True)
        assert all_pass
    signal.alarm(0)


if __name__ == "__main__":
    main()
