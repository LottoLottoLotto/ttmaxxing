# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Python wrapper for 110-core Dual-RISC BF16 Top-K causal mask kernel (`nemochonk_dsa_topk_mask.cpp`)."""
from __future__ import annotations

from pathlib import Path
import ttnn

KERNEL_PATH = str(Path(__file__).resolve().parent / "src" / "nemochonk_dsa_topk_mask.cpp")


def _build_grid_cores(device):
    g = device.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


def run_dsa_topk_mask(
    tot_sc: ttnn.Tensor,
    mask_out: ttnn.Tensor,
    pos0: int,
    K: int = 2048,
) -> ttnn.Tensor:
    """Compute exact top-K causal BF16 attention mask on device across up to 110 cores (zero D2H / CPU / H2D).

    Each tile-row (32 rows) is split into 8 disjoint 64B-aligned row-pair units (2 rows BRISC + 2 rows NCRISC),
    saturating all 110 Tensix cores even for q_sub = 512 (Ht = 16 -> 128 units).
    """
    C = int(tot_sc.shape[2])
    pos1 = int(tot_sc.shape[3])
    assert C % 32 == 0 and pos1 % 32 == 0, f"Shapes must be tile-aligned: C={C}, pos1={pos1}"
    Ht = C // 32
    Wt = pos1 // 32
    total_units = Ht * 8

    device = tot_sc.device()
    all_cores = _build_grid_cores(device)
    n_cores = min(len(all_cores), total_units)
    active_cores = all_cores[:n_cores]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in active_cores])

    src_addr = tot_sc.buffer_address()
    dst_addr = mask_out.buffer_address()

    rt_args = []
    base = total_units // n_cores
    rem = total_units % n_cores
    cur = 0
    for idx, c in enumerate(active_cores):
        cnt = base + (1 if idx < rem else 0)
        rt_args.append((c, [src_addr, dst_addr, cur, cur + cnt, Wt, int(pos0), int(K)]))
        cur += cnt

    ct_args = (
        ttnn.TensorAccessorArgs(tot_sc).get_compile_time_args()
        + ttnn.TensorAccessorArgs(mask_out).get_compile_time_args()
    )

    # Disjoint CBs: 0..3 for BRISC (rows 2*g, 2*g+1), 4..7 for NCRISC (rows 16+2*g, 16+2*g+1)
    cbs = []
    for base_cb in (0, 4):
        cbs.append(ttnn.CBDescriptor(
            total_size=16 * 128, core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=base_cb + 0, data_format=ttnn.bfloat16, page_size=128)],
        ))
        cbs.append(ttnn.CBDescriptor(
            total_size=16 * 128, core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=base_cb + 1, data_format=ttnn.bfloat16, page_size=128)],
        ))
        cbs.append(ttnn.CBDescriptor(
            total_size=4 * 1024, core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=base_cb + 2, data_format=ttnn.uint32, page_size=1024)],
        ))
        cbs.append(ttnn.CBDescriptor(
            total_size=64, core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=base_cb + 3, data_format=ttnn.bfloat16, page_size=64)],
        ))

    k_brisc = ttnn.KernelDescriptor(
        kernel_source=KERNEL_PATH,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct_args,
        runtime_args=rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )
    k_ncrisc = ttnn.KernelDescriptor(
        kernel_source=KERNEL_PATH,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct_args,
        runtime_args=rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )

    prog = ttnn.ProgramDescriptor(
        kernels=[k_brisc, k_ncrisc],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([tot_sc, mask_out], prog)
    return mask_out
