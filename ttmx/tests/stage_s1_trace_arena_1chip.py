#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage S1 (1-chip tiny, 30s deadline): DRAM trace scratch arena + real captured range guard.

Verifies BOTH controls and the positive case on 1 Blackhole chip:
  - Extracts real DRAM & L1 allocations made during trace capture via `ttnn.graph`.
  - Control A (guard OFF, no placeholder): live-at-yield canary IS CORRUPTED by trace replay.
  - Control B (guard ON, no placeholder): address-disjointness guard RAISES before replay.
  - Positive (guard ON, DRAM arena placeholder): every captured DRAM scratch range lies inside
    the arena, canary is strictly disjoint, intra-slice temporaries allocate/free cleanly,
    canary & trace outputs are 0.0 bit-exact across 5 replays, and 0 program-cache growth.
"""
from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _extract_graph_allocs(
    trace_json: Any, *, num_dram_banks: int = 8, trace_region_cutoff: int = 0xF0000000
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Parse ttnn.graph.end_graph_capture() into (dram_ranges, l1_ranges) of (per_bank_addr, per_bank_size).

    `ttnn.graph` reports total tensor byte size across all DRAM banks in `params["size"]`, while
    `params["address"]` is the per-bank offset. For interleaved DRAM tensors, divide by `num_dram_banks`
    (rounding up to 64 B alignment). Ignore the trace command buffer allocated in the reserved top
    trace region (`addr >= trace_region_cutoff`).
    """
    nodes = json.loads(trace_json) if isinstance(trace_json, str) else trace_json
    dram: List[Tuple[int, int]] = []
    l1: List[Tuple[int, int]] = []
    for n in nodes:
        if n.get("node_type") != "buffer_allocate":
            continue
        p = n.get("params") or {}
        try:
            addr = int(p.get("address", 0))
            size = int(p.get("size", 0))
        except Exception:
            continue
        if size <= 0:
            continue
        btype = str(p.get("type", "")).upper()
        if "DRAM" in btype:
            if addr >= trace_region_cutoff:
                continue  # Reserved trace command-buffer region (disjoint from general DRAM allocator)
            per_bank_sz = ((size + num_dram_banks - 1) // num_dram_banks + 63) & ~63
            dram.append((addr, per_bank_sz))
        elif "L1" in btype:
            l1.append((addr, size))
    return dram, l1


def _tensor_dram_range(t: ttnn.Tensor) -> Tuple[int, int]:
    addr = int(t.buffer_address())
    # Interleaved DRAM tensors distribute pages across 8 DRAM banks; per-bank byte span is
    # ceil(num_pages / 8) * aligned_page_size (conservative upper bound: full byte size or bank span).
    n_pages = int(t.buffer_num_pages())
    page_sz = int(t.buffer_aligned_page_size())
    per_bank_pages = (n_pages + 7) // 8
    return addr, per_bank_pages * page_sz


def _ranges_overlap(a0: int, a_sz: int, b0: int, b_sz: int) -> bool:
    return (a0 < b0 + b_sz) and (b0 < a0 + a_sz)


def _assert_disjoint(name: str, t: ttnn.Tensor, scratch_ranges: List[Tuple[int, int]]) -> None:
    t0, t_sz = _tensor_dram_range(t)
    for s0, s_sz in scratch_ranges:
        if _ranges_overlap(t0, t_sz, s0, s_sz):
            raise RuntimeError(
                f"HARD GUARD: live-at-yield tensor '{name}' DRAM [{t0:#x}, {t0 + t_sz:#x}) "
                f"overlaps captured trace scratch [{s0:#x}, {s0 + s_sz:#x})!"
            )


def _run_traced_body(x_in: ttnn.Tensor, w: ttnn.Tensor, out_buf: ttnn.Tensor) -> None:
    # Allocates DRAM intermediates (y1, y2) inside the trace, then writes final result into out_buf
    y1 = ttnn.add(x_in, w)
    y2 = ttnn.mul(y1, w)
    y3 = ttnn.add(y2, x_in)
    ttnn.copy(y3, out_buf)
    y1.deallocate(True)
    y2.deallocate(True)
    y3.deallocate(True)


def main() -> int:
    signal.alarm(30)  # Hard 30s S1 deadline
    t_start = time.perf_counter()
    dev = ttnn.open_device(device_id=0, trace_region_size=16 * 1024 * 1024)
    try:
        # Fixed inputs & output buffer (1024 x 1024 BF16 = 2 MiB total = 256 KiB/bank)
        shape = (1, 1, 1024, 1024)
        x_pt = torch.full(shape, 1.5, dtype=torch.bfloat16)
        w_pt = torch.full(shape, 2.0, dtype=torch.bfloat16)
        x_in = ttnn.from_torch(x_pt, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        w = ttnn.from_torch(w_pt, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        out_buf = ttnn.from_torch(torch.zeros(shape, dtype=torch.bfloat16), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        expected_val = (1.5 + 2.0) * 2.0 + 1.5  # = 8.5

        # Warmup compile BEFORE any trace capture
        _run_traced_body(x_in, w, out_buf)
        ttnn.synchronize_device(dev)
        pc_warm = int(dev.num_program_cache_entries())

        # =====================================================================
        # CONTROL A (guard OFF, no placeholder) & CONTROL B (guard ON, no placeholder)
        # =====================================================================
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        _run_traced_body(x_in, w, out_buf)
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        graph_nodes = ttnn.graph.end_graph_capture()
        ttnn.synchronize_device(dev)
        dram_ranges, l1_ranges = _extract_graph_allocs(graph_nodes)
        assert len(dram_ranges) >= 2, f"Expected DRAM scratch allocs in trace, got {dram_ranges}"
        print(f"[S1] Captured trace allocs: dram={[(hex(a), s) for a, s in dram_ranges]} l1={len(l1_ranges)}", flush=True)

        # Allocate live-at-yield canary WITHOUT placeholder -> lands on trace scratch!
        canary_pt = torch.full(shape, 42.0, dtype=torch.bfloat16)
        canary = ttnn.from_torch(canary_pt, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        print(f"[S1] Control canary DRAM range: ({hex(_tensor_dram_range(canary)[0])}, {_tensor_dram_range(canary)[1]})", flush=True)

        # Control B (guard ON): MUST detect overlap and raise BEFORE replay!
        ctrl_b_raised = False
        try:
            _assert_disjoint("canary", canary, dram_ranges)
        except RuntimeError as exc:
            ctrl_b_raised = True
            print(f"[S1] Control B PASS (guard raised before replay): {exc}", flush=True)
        assert ctrl_b_raised, "Control B FAILED: guard did NOT detect overlap with no placeholder!"

        # Control A (guard OFF): replay trace -> MUST corrupt canary!
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        canary_after = ttnn.to_torch(canary)
        ctrl_a_diff = float((canary_after.float() - 42.0).abs().max().item())
        print(f"[S1] Control A (guard OFF, no placeholder): canary max_abs_diff={ctrl_a_diff:.4f}", flush=True)
        assert ctrl_a_diff > 1.0, f"Control A FAILED: expected canary corruption without placeholder, got diff={ctrl_a_diff}"
        canary.deallocate(True)
        ttnn.release_trace(dev, tid)
        ttnn.synchronize_device(dev)

        # =====================================================================
        # POSITIVE TEST: DRAM arena placeholder + real captured ranges + guard ON
        # =====================================================================
        # 1. Reserve arena S_dram (16 MiB = 4x shape, bottom-up), record [lo, hi), free it
        arena_shape = (1, 1, 2048, 4096)  # 16 MiB BF16 = 2 MiB/bank
        arena = ttnn.from_torch(torch.zeros(arena_shape, dtype=torch.bfloat16), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        arena_lo, arena_sz = _tensor_dram_range(arena)
        arena_hi = arena_lo + arena_sz
        arena.deallocate(True)

        # 2. Capture trace and record REAL DRAM/L1 scratch allocations
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        tid2 = ttnn.begin_trace_capture(dev, cq_id=0)
        _run_traced_body(x_in, w, out_buf)
        ttnn.end_trace_capture(dev, tid2, cq_id=0)
        graph_nodes2 = ttnn.graph.end_graph_capture()
        ttnn.synchronize_device(dev)
        dram_ranges2, l1_ranges2 = _extract_graph_allocs(graph_nodes2)

        # Verify EVERY captured DRAM scratch allocation landed inside [arena_lo, arena_hi)
        for s0, s_sz in dram_ranges2:
            if not (s0 >= arena_lo and s0 + s_sz <= arena_hi):
                raise RuntimeError(
                    f"CAPTURE FAIL: trace scratch [{s0:#x}, {s0 + s_sz:#x}) landed outside arena [{arena_lo:#x}, {arena_hi:#x})!"
                )

        # 3. Immediately re-allocate placeholder covering [arena_lo, arena_hi) while trace lives
        placeholder = ttnn.from_torch(torch.zeros(arena_shape, dtype=torch.bfloat16), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ph_lo, ph_sz = _tensor_dram_range(placeholder)
        assert ph_lo == arena_lo and ph_sz == arena_sz, (
            f"Placeholder [{ph_lo:#x}, {ph_lo + ph_sz:#x}) != arena [{arena_lo:#x}, {arena_hi:#x})"
        )
        print(f"[S1] Arena & placeholder locked at [{ph_lo:#x}, {ph_lo + ph_sz:#x}), {len(dram_ranges2)} trace DRAM ranges inside", flush=True)

        # 4. Allocate live-at-yield canary + simulate intra-slice temporaries + 5 replays
        canary2 = ttnn.from_torch(canary_pt, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        for rep in range(5):
            # Intra-slice temporary allocated and freed before yield
            tmp = ttnn.add(canary2, x_in)
            tmp.deallocate(True)
            # Yield point checks: address disjointness + zero program-cache growth
            _assert_disjoint("canary2", canary2, dram_ranges2)
            assert int(dev.num_program_cache_entries()) == pc_warm, "Program cache grew under live trace!"
            ttnn.execute_trace(dev, tid2, cq_id=0, blocking=True)

        canary2_after = ttnn.to_torch(canary2)
        out_after = ttnn.to_torch(out_buf)
        c2_diff = float((canary2_after.float() - 42.0).abs().max().item())
        o_diff = float((out_after.float() - expected_val).abs().max().item())
        print(f"[S1] Positive PASS: canary2_diff={c2_diff:.6f} out_diff={o_diff:.6f} pc={int(dev.num_program_cache_entries())}=={pc_warm} elapsed={time.perf_counter() - t_start:.2f}s", flush=True)
        assert c2_diff == 0.0 and o_diff == 0.0

        canary2.deallocate(True)
        placeholder.deallocate(True)
        ttnn.release_trace(dev, tid2)
        x_in.deallocate(True)
        w.deallocate(True)
        out_buf.deallocate(True)
        ttnn.synchronize_device(dev)
        print("S1 1-CHIP TINY ARENA + BOTH CONTROLS + GUARD: ALL PASS", flush=True)
        return 0
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    sys.exit(main())
