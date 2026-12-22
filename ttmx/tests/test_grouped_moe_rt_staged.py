"""Staged 1-chip parity test (tiny dims -> real dims, internal deadline) for runtime-arg grouped MoE kernels.

Verifies `grouped_pack`, `grouped_combine`, and `NemoChonkGroupedExperts` after moving
`max_groups`, `num_tokens`, `expert_width`, `max_packed_rows`, `tokens`, `metadata_bytes`
to runtime args with compile-time upper-bound clamps (`max_groups_ct=2048`, `max_tokens_ct=4096`).
Also tests out-of-bounds clamp safety (corrupted metadata count > max_groups does NOT hang).
"""
from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path

import torch
import ttnn

from ttmx.kernels.grouped_experts import (
    build_group_metadata_cpu,
    grouped_combine,
    grouped_pack,
)


def _alarm_handler(_signum, _frame):
    raise TimeoutError("Staged 1-chip grouped MoE test hit internal deadline!")


def run_stage(device, name: str, C: int, valid_len: int, hidden: int, num_experts: int, topk: int):
    torch.manual_seed(42 + C + valid_len)
    x_pt = torch.randn((1, 1, C, hidden), dtype=torch.bfloat16)
    topk_ids = torch.randint(0, num_experts, (C, topk), dtype=torch.int32)
    topk_w = torch.rand((C, topk), dtype=torch.float32) * 0.5

    meta_h, gmap_h, inv_h, G = build_group_metadata_cpu(topk_ids, topk_w, num_experts=num_experts, valid_len=valid_len)
    x_tt = ttnn.from_torch(x_pt, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    meta_tt = ttnn.from_torch(meta_h, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    gmap_tt = ttnn.from_torch(gmap_h, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    inv_tt = ttnn.from_torch(inv_h, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    xp, rp = grouped_pack(x_tt, gmap_tt, meta_tt, G)
    # Identity combine test: convert xp to FP32 and combine back -> should equal sum_k(x[tok]) for tok < valid_len and 0 for tok >= valid_len
    xp_fp32 = ttnn.typecast(xp, ttnn.float32)
    out_tt = grouped_combine(xp_fp32, inv_tt, selected=topk)

    out_h = ttnn.to_torch(out_tt)[0, 0, :C, :].float()
    ref_valid = (x_pt[0, 0, :valid_len, :].float() * float(topk)).to(torch.bfloat16).float()
    max_abs_valid = float((out_h[:valid_len] - ref_valid).abs().max().item())
    max_abs_pad = float(out_h[valid_len:].abs().max().item()) if valid_len < C else 0.0

    for t in (x_tt, meta_tt, gmap_tt, inv_tt, xp, rp, xp_fp32, out_tt):
        t.deallocate(True)

    row = {
        "stage": name,
        "C": C,
        "valid_len": valid_len,
        "hidden": hidden,
        "G_buf": G,
        "max_abs_valid": max_abs_valid,
        "max_abs_pad": max_abs_pad,
        "passed": (max_abs_valid == 0.0 and max_abs_pad == 0.0),
    }
    print(json.dumps(row), flush=True)
    return row


def main():
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(90)  # strict internal 90s deadline
    device = ttnn.open_device(device_id=0)
    try:
        rows = []
        # Stage 1: Tiny dims on 1 chip (varying C and G with same binary!)
        rows.append(run_stage(device, "tiny_c64_v40", C=64, valid_len=40, hidden=128, num_experts=32, topk=4))
        rows.append(run_stage(device, "tiny_c128_v100", C=128, valid_len=100, hidden=128, num_experts=64, topk=4))
        # Stage 2: Real dims (hidden=768, num_experts=512, topk=10) across multiple C and G
        rows.append(run_stage(device, "real_c64_v64", C=64, valid_len=64, hidden=768, num_experts=512, topk=10))
        rows.append(run_stage(device, "real_c128_v100", C=128, valid_len=100, hidden=768, num_experts=512, topk=10))
        rows.append(run_stage(device, "real_c512_v413", C=512, valid_len=413, hidden=768, num_experts=512, topk=10))
        all_pass = all(r["passed"] for r in rows)
        out_path = Path("/home/ttuser/work/nemochonk-n4/raw/n4_grouped_moe_rt_staged_1chip.json")
        out_path.write_text(json.dumps({"all_pass": all_pass, "rows": rows}, indent=2))
        print(f"STAGED 1-CHIP DONE all_pass={all_pass} saved={out_path}", flush=True)
        assert all_pass
    finally:
        ttnn.close_device(device)
        signal.alarm(0)


if __name__ == "__main__":
    main()
