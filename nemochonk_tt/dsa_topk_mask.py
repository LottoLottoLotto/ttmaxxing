"""Python wrapper for exact on-device BF16 Top-K causal mask kernel (`nemochonk_dsa_topk_mask.cpp`, Dual-RISC)."""
from __future__ import annotations

from pathlib import Path
import ttnn

KERNEL_PATH = str(Path(__file__).resolve().parent / "kernels" / "nemochonk_dsa_topk_mask.cpp")


def _build_grid_cores(device):
    g = device.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


def run_dsa_topk_mask(
    tot_sc: ttnn.Tensor,
    mask_out: ttnn.Tensor,
    pos0: int,
    K: int = 2048,
) -> ttnn.Tensor:
    """Compute exact top-K causal BF16 attention mask on device (zero D2H / CPU / H2D).

    Args:
        tot_sc:   [1, 1, C, pos1] BF16 TILE_LAYOUT (C % 32 == 0, pos1 % 32 == 0)
        mask_out: [1, 1, C, pos1] BF16 TILE_LAYOUT (pre-allocated output)
        pos0:     starting token position of this chunk
        K:        top-K count (default 2048)
    """
    C = int(tot_sc.shape[2])
    pos1 = int(tot_sc.shape[3])
    assert C % 32 == 0 and pos1 % 32 == 0, f"Shapes must be tile-aligned: C={C}, pos1={pos1}"
    Ht = C // 32
    Wt = pos1 // 32

    device = tot_sc.device()
    all_cores = _build_grid_cores(device)
    n_cores = min(len(all_cores), Ht)
    active_cores = all_cores[:n_cores]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in active_cores])

    src_addr = tot_sc.buffer_address()
    dst_addr = mask_out.buffer_address()

    rt_args = []
    base = Ht // n_cores
    rem = Ht % n_cores
    cur = 0
    for idx, c in enumerate(active_cores):
        cnt = base + (1 if idx < rem else 0)
        rt_args.append((c, [src_addr, dst_addr, cur, cur + cnt, Wt, int(pos0), int(K)]))
        cur += cnt

    ct_args = (
        ttnn.TensorAccessorArgs(tot_sc).get_compile_time_args()
        + ttnn.TensorAccessorArgs(mask_out).get_compile_time_args()
    )

    # Disjoint CBs: 0..3 for BRISC (rows 0..15), 4..7 for NCRISC (rows 16..31)
    cbs = []
    for base_cb in (0, 4):
        cbs.append(ttnn.CBDescriptor(
            total_size=4 * 1024, core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=base_cb + 0, data_format=ttnn.bfloat16, page_size=1024)],
        ))
        cbs.append(ttnn.CBDescriptor(
            total_size=4 * 1024, core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=base_cb + 1, data_format=ttnn.bfloat16, page_size=1024)],
        ))
        cbs.append(ttnn.CBDescriptor(
            total_size=16 * 1024, core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=base_cb + 2, data_format=ttnn.bfloat16, page_size=1024)],
        ))
        cbs.append(ttnn.CBDescriptor(
            total_size=1024, core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=base_cb + 3, data_format=ttnn.bfloat16, page_size=1024)],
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
