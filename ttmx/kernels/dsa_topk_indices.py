# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Python wrappers for LC1 Dual-RISC 10-bit-radix multi-core Top-K ascending index selector."""
from __future__ import annotations

from pathlib import Path
import ttnn

_SRC_DIR = Path(__file__).resolve().parent / "src"
_IW_PACK_KERNEL = str(_SRC_DIR / "nemochonk_dsa_iw_pack.cpp")
_WORKERS_KERNEL = str(_SRC_DIR / "nemochonk_dsa_topk_workers.cpp")
_COORD_KERNEL = str(_SRC_DIR / "nemochonk_dsa_topk_indices.cpp")
_COARSE_BINS = 1024
_MAX_WORKER_CAND = 2048
_MAX_TOTAL_CAND = 32768


def workers_per_lane_for_B(B: int, max_s: int = 32768) -> int:
    """Bit-exact Dual-RISC worker count per lane (always even; 2 workers per core).
    With the 17-bit speculative-threshold fast path skipping coarse_hist on hit,
    more workers directly accelerate Stage 1 DRAM scanning."""
    if B == 1:
        if max_s <= 8192:
            return 16
        if max_s <= 32768:
            return 32
        return 64
    if B <= 4:
        return 16 if max_s > 32768 else 8
    return 12


def _is_dram(t: ttnn.Tensor) -> int:
    return 1 if t.memory_config().buffer_type == ttnn.BufferType.DRAM else 0


def run_dsa_iw_pack(iw_pad: ttnn.Tensor, w_iw_out: ttnn.Tensor, *, B: int) -> None:
    """Pack [1, 1, B, 32] FP32 TILE iw_pad into block-diagonal [1, 1, B, 4*B] FP32 TILE w_iw_out (~2 us)."""
    assert 1 <= B <= 8
    c = ttnn.CoreCoord(0, 0)
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])
    ct_args = [_is_dram(iw_pad), _is_dram(w_iw_out)]
    rt_args = [(c, [iw_pad.buffer_address(), w_iw_out.buffer_address(), int(B)])]
    cbs = [
        ttnn.CBDescriptor(total_size=4096, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.float32, 4096)]),
        ttnn.CBDescriptor(total_size=4096, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.float32, 4096)]),
    ]
    k = ttnn.KernelDescriptor(
        kernel_source=_IW_PACK_KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cs,
        compile_time_args=ct_args,
        runtime_args=rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([iw_pad, w_iw_out], ttnn.ProgramDescriptor(kernels=[k], cbs=cbs))


def _worker_core_grid(B: int, n_cores_per_lane: int):
    cores = []
    for b in range(B):
        for ci in range(n_cores_per_lane):
            idx = b * n_cores_per_lane + ci
            cores.append((b, ci, ttnn.CoreCoord(idx % 11, idx // 11)))
    return cores


def run_dsa_topk_pipeline(
    tot_sc: ttnn.Tensor,
    cur_pos: ttnn.Tensor,
    page_table: ttnn.Tensor,
    coarse_hist: ttnn.Tensor,
    meta_buf: ttnn.Tensor,
    cand_buf: ttnn.Tensor,
    counts_buf: ttnn.Tensor,
    out_idx: ttnn.Tensor,
    out_len: ttnn.Tensor,
    *,
    B: int,
    K: int = 2048,
    max_blocks: int,
    max_seq_len: int,
    skip_sparse_stages: bool = False,
) -> None:
    """Run 4-stage Dual-RISC 10-bit-radix Top-K ascending index selection."""
    assert 1 <= B <= 8, f"B must be in 1..8, got {B}"
    n_w = workers_per_lane_for_B(B, max_s=int(tot_sc.shape[3]))
    n_cores_per_lane = (n_w + 1) // 2
    pt_stride = int(page_table.shape[1])
    pool_wt = int(tot_sc.shape[3]) // 32

    if not skip_sparse_stages:
        w_entries = _worker_core_grid(B, n_cores_per_lane)
        w_cs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for _, _, c in w_entries])
        pt_bytes = max(64, ((pt_stride * 4 + 63) // 64) * 64)

        # Stage 1: Dual-RISC (BRISC + NCRISC) 10-bit coarse histogram + speculative pivot emit
        ct1 = [
            1, int(K), int(max_blocks), int(pt_stride), int(max_seq_len), int(n_w),
            _is_dram(tot_sc), _is_dram(cur_pos), _is_dram(page_table),
            _is_dram(coarse_hist), _is_dram(cand_buf), _is_dram(counts_buf), _is_dram(meta_buf),
        ]
        rt1 = [
            (c, [
                tot_sc.buffer_address(), cur_pos.buffer_address(), page_table.buffer_address(),
                coarse_hist.buffer_address(), cand_buf.buffer_address(), counts_buf.buffer_address(),
                b, ci, int(B), pool_wt, meta_buf.buffer_address(),
            ])
            for b, ci, c in w_entries
        ]
        cbs1 = []
        for off in (0, 4):
            cbs1.extend([
                ttnn.CBDescriptor(total_size=16 * 128, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(off + 0, ttnn.uint32, 2048)]),
                ttnn.CBDescriptor(total_size=_COARSE_BINS * 4, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(off + 1, ttnn.uint32, _COARSE_BINS * 4)]),
                ttnn.CBDescriptor(total_size=pt_bytes, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(off + 2, ttnn.uint32, pt_bytes)]),
                ttnn.CBDescriptor(total_size=256, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(off + 3, ttnn.uint32, 256)]),
            ])
        cbs1.extend([
            ttnn.CBDescriptor(total_size=_MAX_WORKER_CAND * 8, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(8, ttnn.uint32, _MAX_WORKER_CAND * 8)]),
            ttnn.CBDescriptor(total_size=_MAX_WORKER_CAND * 8, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(9, ttnn.uint32, _MAX_WORKER_CAND * 8)]),
        ])
        k1_b = ttnn.KernelDescriptor(
            kernel_source=_WORKERS_KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=w_cs, compile_time_args=ct1, runtime_args=rt1, config=ttnn.WriterConfigDescriptor(),
        )
        k1_n = ttnn.KernelDescriptor(
            kernel_source=_WORKERS_KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=w_cs, compile_time_args=ct1, runtime_args=rt1, config=ttnn.ReaderConfigDescriptor(),
        )
        ttnn.generic_op([tot_sc, cur_pos, page_table, coarse_hist, cand_buf, counts_buf, meta_buf], ttnn.ProgramDescriptor(kernels=[k1_b, k1_n], cbs=cbs1))

        # Stage 2: 1 core/lane fused speculative-threshold fast path (skips coarse_hist + Stages 3/4 on hit!)
        c_cores = [ttnn.CoreCoord(b, 0) for b in range(B)]
        c_cs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in c_cores])
        meta2_bytes = ((192 + n_w * 64 + 63) // 64) * 64
        ct2 = [
            2, int(K), int(max_seq_len), int(n_w),
            _is_dram(cur_pos), _is_dram(coarse_hist), _is_dram(meta_buf), _is_dram(counts_buf),
            _is_dram(out_idx), _is_dram(out_len), _is_dram(cand_buf),
        ]
        rt2 = [
            (c_cores[b], [
                cur_pos.buffer_address(), coarse_hist.buffer_address(), meta_buf.buffer_address(),
                counts_buf.buffer_address(), out_idx.buffer_address(), out_len.buffer_address(),
                b, int(K), int(B), cand_buf.buffer_address(),
            ])
            for b in range(B)
        ]
        cbs2 = [
            ttnn.CBDescriptor(total_size=meta2_bytes, core_ranges=c_cs, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, meta2_bytes)]),
            ttnn.CBDescriptor(total_size=5 * _COARSE_BINS * 4, core_ranges=c_cs, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.uint32, 5 * _COARSE_BINS * 4)]),
            ttnn.CBDescriptor(total_size=_MAX_TOTAL_CAND * 8, core_ranges=c_cs, format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.uint32, _MAX_TOTAL_CAND * 8)]),
            ttnn.CBDescriptor(total_size=4 * _MAX_WORKER_CAND * 8, core_ranges=c_cs, format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.uint32, 4 * _MAX_WORKER_CAND * 8)]),
        ]
        k2 = ttnn.KernelDescriptor(
            kernel_source=_COORD_KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=c_cs, compile_time_args=ct2, runtime_args=rt2, config=ttnn.WriterConfigDescriptor(),
        )
        ttnn.generic_op([cur_pos, coarse_hist, meta_buf, counts_buf, out_idx, out_len, cand_buf], ttnn.ProgramDescriptor(kernels=[k2], cbs=cbs2))

        # Stage 3: Dual-RISC fallback (exits in ~2 us when Stage 1 speculative pivot hit!)
        ct3 = [
            3, int(K), int(max_blocks), int(pt_stride), int(max_seq_len), int(n_w),
            _is_dram(tot_sc), _is_dram(cur_pos), _is_dram(page_table),
            _is_dram(meta_buf), _is_dram(cand_buf), _is_dram(counts_buf), 1,
        ]
        rt3 = [
            (c, [
                tot_sc.buffer_address(), cur_pos.buffer_address(), page_table.buffer_address(),
                meta_buf.buffer_address(), cand_buf.buffer_address(), counts_buf.buffer_address(),
                b, ci, int(B), pool_wt, 0,
            ])
            for b, ci, c in w_entries
        ]
        cbs3 = []
        for off in (0, 4):
            cbs3.extend([
                ttnn.CBDescriptor(total_size=16 * 128, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(off + 0, ttnn.uint32, 2048)]),
                ttnn.CBDescriptor(total_size=_MAX_WORKER_CAND * 8, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(off + 1, ttnn.uint32, _MAX_WORKER_CAND * 8)]),
                ttnn.CBDescriptor(total_size=pt_bytes, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(off + 2, ttnn.uint32, pt_bytes)]),
                ttnn.CBDescriptor(total_size=256, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(off + 3, ttnn.uint32, 256)]),
            ])
        cbs3.extend([
            ttnn.CBDescriptor(total_size=64, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(8, ttnn.uint32, 64)]),
            ttnn.CBDescriptor(total_size=64, core_ranges=w_cs, format_descriptors=[ttnn.CBFormatDescriptor(9, ttnn.uint32, 64)]),
        ])
        k3_b = ttnn.KernelDescriptor(
            kernel_source=_WORKERS_KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=w_cs, compile_time_args=ct3, runtime_args=rt3, config=ttnn.WriterConfigDescriptor(),
        )
        k3_n = ttnn.KernelDescriptor(
            kernel_source=_WORKERS_KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=w_cs, compile_time_args=ct3, runtime_args=rt3, config=ttnn.ReaderConfigDescriptor(),
        )
        ttnn.generic_op([tot_sc, cur_pos, page_table, meta_buf, cand_buf, counts_buf], ttnn.ProgramDescriptor(kernels=[k3_b, k3_n], cbs=cbs3))

    # Stage 4: 1 core/lane pipelined 4x merge & emit strictly ascending top-K
    c_cores = [ttnn.CoreCoord(b, 0) for b in range(B)]
    c_cs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in c_cores])
    meta_bytes = ((192 + n_w * 64 + 63) // 64) * 64
    ct4 = [
        4, int(K), int(max_seq_len), int(n_w),
        _is_dram(cur_pos), _is_dram(meta_buf), _is_dram(cand_buf), _is_dram(counts_buf),
        _is_dram(out_idx), _is_dram(out_len), 1,
    ]
    rt4 = [
        (c_cores[b], [
            cur_pos.buffer_address(), meta_buf.buffer_address(), cand_buf.buffer_address(),
            counts_buf.buffer_address(), out_idx.buffer_address(), out_len.buffer_address(),
            b, int(K), int(B), 0,
        ])
        for b in range(B)
    ]
    cbs4 = [
        ttnn.CBDescriptor(total_size=meta_bytes, core_ranges=c_cs, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, meta_bytes)]),
        ttnn.CBDescriptor(total_size=int(K) * 4, core_ranges=c_cs, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.uint32, int(K) * 4)]),
        ttnn.CBDescriptor(total_size=_MAX_TOTAL_CAND * 8, core_ranges=c_cs, format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.uint32, _MAX_TOTAL_CAND * 8)]),
        ttnn.CBDescriptor(total_size=4 * _MAX_WORKER_CAND * 8, core_ranges=c_cs, format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.uint32, 4 * _MAX_WORKER_CAND * 8)]),
        ttnn.CBDescriptor(total_size=512 * 4, core_ranges=c_cs, format_descriptors=[ttnn.CBFormatDescriptor(4, ttnn.uint32, 2048)]),
    ]
    k4 = ttnn.KernelDescriptor(
        kernel_source=_COORD_KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=c_cs, compile_time_args=ct4, runtime_args=rt4, config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([cur_pos, meta_buf, cand_buf, counts_buf, out_idx, out_len], ttnn.ProgramDescriptor(kernels=[k4], cbs=cbs4))
