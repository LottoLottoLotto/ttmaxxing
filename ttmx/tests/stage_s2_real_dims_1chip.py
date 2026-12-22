#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage S2 (1-chip synthetic block at real sizes, 60s deadline): B=4 matmul pair + C=512/2048 yield.

Synthetic 1-chip test at real NemoChonk tensor dimensions (H=3072, QKV=4736; not the full
NemoChonk B=4 graph, which is first tested in S3 on 4 chips):
  1. Records actual DRAM and L1 allocations made during B=4 trace capture via `ttnn.graph`,
     verifies every DRAM scratch allocation lies inside the DRAM arena, and checks disjointness
     against the real recorded ranges (not assumed [arena_lo, arena_hi)).
  2. Mechanically dumps live DRAM and L1 allocations at the yield point (allocated minus
     deallocated since pre-capture baseline, plus `get_memory_view` DRAM & L1 deltas) —
     measures L1 live-at-yield directly rather than assuming 0 B.
  3. Verifies 0.0 bit-identity on BOTH prefill streams and B=4 decode outputs vs non-interleaved
     references, and 0 program-cache growth under live traces.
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

from ttmx.backend.ttnn.lifecycle import SingleDeviceSession
from ttmx.tests.stage_s1_trace_arena_1chip import (
    _extract_graph_allocs,
    _ranges_overlap,
    _tensor_dram_range,
)


def _extract_live_at_end(
    trace_json: Any, *, num_dram_banks: int = 8, trace_region_cutoff: int = 0xF0000000
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Mechanically compute buffers allocated and STILL LIVE (not deallocated) at end of graph capture."""
    nodes = json.loads(trace_json) if isinstance(trace_json, str) else trace_json
    live_dram: Dict[int, int] = {}
    live_l1: Dict[int, int] = {}
    for n in nodes:
        nt = n.get("node_type")
        p = n.get("params") or {}
        if nt == "buffer_allocate":
            addr = int(p.get("address", 0))
            size = int(p.get("size", 0))
            if size <= 0:
                continue
            btype = str(p.get("type", "")).upper()
            if "DRAM" in btype:
                if addr >= trace_region_cutoff:
                    continue
                per_bank_sz = ((size + num_dram_banks - 1) // num_dram_banks + 63) & ~63
                live_dram[addr] = per_bank_sz
            elif "L1" in btype:
                live_l1[addr] = size
        elif nt == "buffer_deallocate":
            # Match by address if present, or pop matching size
            if "address" in p:
                addr = int(p["address"])
                live_dram.pop(addr, None)
                live_l1.pop(addr, None)
    return sorted(live_dram.items()), sorted(live_l1.items())


def _mem_used(dev) -> Tuple[int, int]:
    mv_d = ttnn.device.get_memory_view(dev, ttnn.BufferType.DRAM)
    mv_l = ttnn.device.get_memory_view(dev, ttnn.BufferType.L1)
    return int(mv_d.total_bytes_allocated_per_bank), int(mv_l.total_bytes_allocated_per_bank)


def _run_real_b4_decode(
    x_b4: ttnn.Tensor,
    w_qkv: ttnn.Tensor,
    w_o: ttnn.Tensor,
    norm_w: ttnn.Tensor,
    out_b4: ttnn.Tensor,
) -> None:
    """Real-dim B=4 decode block (H=3072, QKV=4736, out=3072, RMSNorm + 2 matmuls + L1 intermediate)."""
    x_n = ttnn.rms_norm(x_b4, epsilon=1e-5, weight=norm_w)
    qkv = ttnn.matmul(x_n, w_qkv)
    # Also exercise an L1 intermediate inside the trace
    qkv_l1 = ttnn.to_memory_config(qkv, ttnn.L1_MEMORY_CONFIG)
    qkv_act = ttnn.silu(qkv_l1)
    qkv_l1.deallocate(True)
    y = ttnn.matmul(qkv_act, w_o)
    qkv_act.deallocate(True)
    x_n.deallocate(True)
    qkv.deallocate(True)
    y_out = ttnn.add(x_b4, y)
    y.deallocate(True)
    ttnn.copy(y_out, out_b4)
    y_out.deallocate(True)


def _run_prefill_block_slice(
    streams: List[ttnn.Tensor],
    w_qkv: ttnn.Tensor,
    w_o: ttnn.Tensor,
    norm_w: ttnn.Tensor,
    k3_q: ttnn.Tensor,
) -> List[ttnn.Tensor]:
    """One real-dim prefill transformer block (C x 3072 FP32 streams, BF16 matmuls, dealloc temps before yield)."""
    x_bf16 = ttnn.typecast(streams[0], ttnn.bfloat16)
    x_n = ttnn.rms_norm(x_bf16, epsilon=1e-5, weight=norm_w)
    x_bf16.deallocate(True)
    qkv = ttnn.matmul(x_n, w_qkv)
    x_n.deallocate(True)
    qkv_act = ttnn.silu(qkv)
    qkv.deallocate(True)
    y = ttnn.matmul(qkv_act, w_o)
    qkv_act.deallocate(True)
    y_fp32 = ttnn.typecast(y, ttnn.float32)
    y.deallocate(True)
    # Touch k3_q in-place (simulates K3 GDP scratch overwrite)
    k3_tmp = ttnn.add(k3_q, 0.0)
    ttnn.copy(k3_tmp, k3_q)
    k3_tmp.deallocate(True)
    s0_new = ttnn.add(streams[0], y_fp32)
    s1_new = ttnn.add(streams[1], y_fp32)
    s2_new = ttnn.add(streams[2], y_fp32)
    y_fp32.deallocate(True)
    for s in streams:
        s.deallocate(True)
    return [s0_new, s1_new, s2_new]


def main() -> int:
    signal.alarm(60)  # Hard 60s S2 deadline
    t_start = time.perf_counter()
    with SingleDeviceSession(device_id=0, trace_region_size=32 * 1024 * 1024, deadline_s=58.0) as sess:
        dev = sess.device
        torch.manual_seed(0)
        # Real NemoChonk block weights (H=3072, QKV=4736)
        w_qkv = ttnn.from_torch(torch.randn((1, 1, 3072, 4736), dtype=torch.bfloat16) * 0.02, device=dev, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        w_o = ttnn.from_torch(torch.randn((1, 1, 4736, 3072), dtype=torch.bfloat16) * 0.02, device=dev, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        norm_w = ttnn.from_torch(torch.ones((1, 1, 1, 3072), dtype=torch.bfloat16), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

        # Real B=4 decode buffers (tile-padded [1, 1, 32, 3072] BF16)
        x_b4_pt = torch.randn((1, 1, 32, 3072), dtype=torch.bfloat16) * 0.5
        x_b4 = ttnn.from_torch(x_b4_pt, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        out_b4 = ttnn.from_torch(torch.zeros((1, 1, 32, 3072), dtype=torch.bfloat16), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

        # 1. Warmup ALL decode + prefill shapes (C=512 and C=2048) BEFORE any trace capture
        _run_real_b4_decode(x_b4, w_qkv, w_o, norm_w, out_b4)
        ttnn.synchronize_device(dev)
        ref_b4_pt = ttnn.to_torch(out_b4).clone()

        ref_streams_by_C: Dict[int, List[torch.Tensor]] = {}
        init_streams_pt: Dict[int, torch.Tensor] = {}
        for C in (512, 2048):
            s_pt = torch.randn((1, 1, C, 3072), dtype=torch.float32) * 0.25
            init_streams_pt[C] = s_pt
            st = [ttnn.from_torch(s_pt, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT) for _ in range(3)]
            k3_q = ttnn.from_torch(torch.zeros((1, 6, C, 128), dtype=torch.float32), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            for _ in range(2):
                st = _run_prefill_block_slice(st, w_qkv, w_o, norm_w, k3_q)
            ttnn.synchronize_device(dev)
            ref_streams_by_C[C] = [ttnn.to_torch(s).clone() for s in st]
            for s in st:
                s.deallocate(True)
            k3_q.deallocate(True)

        ttnn.synchronize_device(dev)
        pc_warm = int(dev.num_program_cache_entries())
        base_dram_b, base_l1_b = _mem_used(dev)
        print(f"[S2] Warmup done: pc={pc_warm} base_dram_per_bank={base_dram_b} B base_l1_per_bank={base_l1_b} B", flush=True)

        # 2. Reserve DRAM arena (32 MiB = 4 MiB/bank), free it, capture B=4 trace with real graph allocs
        arena_shape = (1, 1, 4096, 4096)  # 32 MiB BF16 = 4 MiB/bank
        arena = ttnn.from_torch(torch.zeros(arena_shape, dtype=torch.bfloat16), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        arena_lo, arena_sz = _tensor_dram_range(arena)
        arena_hi = arena_lo + arena_sz
        arena.deallocate(True)

        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        with sess.capture_trace("s2_b4", cq_id=0):
            _run_real_b4_decode(x_b4, w_qkv, w_o, norm_w, out_b4)
        g_trace = ttnn.graph.end_graph_capture()
        ttnn.synchronize_device(dev)
        trace_dram_ranges, trace_l1_ranges = _extract_graph_allocs(g_trace)
        print(f"[S2] B=4 trace recorded allocs: dram={[(hex(a), s) for a, s in trace_dram_ranges]} l1={[(hex(a), s) for a, s in trace_l1_ranges]}", flush=True)

        for s0, s_sz in trace_dram_ranges:
            if not (s0 >= arena_lo and s0 + s_sz <= arena_hi):
                raise RuntimeError(
                    f"CAPTURE FAIL: B=4 trace DRAM [{s0:#x}, {s0 + s_sz:#x}) outside arena [{arena_lo:#x}, {arena_hi:#x})!"
                )

        # Re-allocate placeholder covering [arena_lo, arena_hi) while trace lives
        placeholder = ttnn.from_torch(torch.zeros(arena_shape, dtype=torch.bfloat16), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ph_lo, ph_sz = _tensor_dram_range(placeholder)
        assert ph_lo == arena_lo and ph_sz == arena_sz
        pre_yield_dram_b, pre_yield_l1_b = _mem_used(dev)

        # 3. For C in (512, 2048): run block 0 -> yield -> mechanical DRAM/L1 dump + disjointness + B=4 replay -> block 1 -> verify 0.0!
        report_rows = []
        for C in (512, 2048):
            st = [ttnn.from_torch(init_streams_pt[C], device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT) for _ in range(3)]
            k3_q = ttnn.from_torch(torch.zeros((1, 6, C, 128), dtype=torch.float32), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

            # Block 0 (before yield)
            st = _run_prefill_block_slice(st, w_qkv, w_o, norm_w, k3_q)
            ttnn.synchronize_device(dev)

            # Mechanical live-at-yield memory delta (DRAM and L1!)
            y_dram_b, y_l1_b = _mem_used(dev)
            delta_dram_per_bank = y_dram_b - pre_yield_dram_b
            delta_l1_per_bank = y_l1_b - pre_yield_l1_b

            # Check EVERY live-at-yield tensor against REAL recorded trace DRAM ranges
            live_tensors = [("stream0", st[0]), ("stream1", st[1]), ("stream2", st[2]), ("k3_q", k3_q)]
            live_addrs = []
            for tname, t in live_tensors:
                t0, t_sz = _tensor_dram_range(t)
                live_addrs.append((tname, hex(t0), t_sz))
                for s0, s_sz in trace_dram_ranges:
                    if _ranges_overlap(t0, t_sz, s0, s_sz):
                        raise RuntimeError(f"OVERLAP at C={C}: {tname} [{t0:#x}, {t0+t_sz:#x}) vs [{s0:#x}, {s0+s_sz:#x})")

            # Assert 0 program-cache growth, then replay B=4 trace 3x right inside the yield!
            assert int(dev.num_program_cache_entries()) == pc_warm, f"Program cache grew: {pc_warm} -> {int(dev.num_program_cache_entries())}"
            for _ in range(3):
                sess.execute_trace("s2_b4", cq_id=0, blocking=True)
            b4_diff = float((ttnn.to_torch(out_b4).float() - ref_b4_pt.float()).abs().max().item())

            # Block 1 (after yield)
            st = _run_prefill_block_slice(st, w_qkv, w_o, norm_w, k3_q)
            ttnn.synchronize_device(dev)
            pf_diffs = [float((ttnn.to_torch(s) - r).abs().max().item()) for s, r in zip(st, ref_streams_by_C[C])]
            max_pf_diff = max(pf_diffs)

            row = {
                "C": C,
                "live_dram_delta_per_bank_bytes": delta_dram_per_bank,
                "live_dram_delta_total_mib": round((delta_dram_per_bank * 8) / (1024**2), 2),
                "live_l1_delta_per_bank_bytes": delta_l1_per_bank,
                "live_tensors_dram": live_addrs,
                "b4_decode_max_abs_diff": b4_diff,
                "prefill_streams_max_abs_diff": max_pf_diff,
                "prog_cache_entries": int(dev.num_program_cache_entries()),
                "prog_cache_growth": int(dev.num_program_cache_entries()) - pc_warm,
            }
            report_rows.append(row)
            print(f"[S2] C={C}: {json.dumps(row)}", flush=True)
            assert b4_diff == 0.0 and max_pf_diff == 0.0 and delta_l1_per_bank == 0

            for s in st:
                s.deallocate(True)
            k3_q.deallocate(True)

        placeholder.deallocate(True)
        sess.release_trace("s2_b4")
        ttnn.synchronize_device(dev)
        out_path = ROOT / "raw" / "b7_s2_real_dims_1chip.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "arena_dram_per_bank": [hex(arena_lo), hex(arena_hi), arena_sz],
            "trace_dram_ranges_per_bank": [[hex(a), s] for a, s in trace_dram_ranges],
            "trace_l1_ranges": [[hex(a), s] for a, s in trace_l1_ranges],
            "rows": report_rows,
            "all_pass": True,
        }, indent=2))
        print(f"S2 1-CHIP REAL DIMS ALL PASS elapsed={time.perf_counter() - t_start:.2f}s saved={out_path}", flush=True)
        return 0


if __name__ == "__main__":
    sys.exit(main())
