"""Zero-host-roundtrip on-device tile-range copy into DSA/MTP paged KV caches (`nemochonk_kv_tile_copy.cpp`)."""
from __future__ import annotations

from pathlib import Path
import ttnn

KERNEL_PATH = str(Path(__file__).resolve().parent / "src" / "nemochonk_kv_tile_copy.cpp")


def _build_grid_cores(device):
    g = device.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


def copy_tiles_to_paged_kv(
    src: ttnn.Tensor,
    dst_paged: ttnn.Tensor,
    pos0: int,
    C: int,
    head_dim: int,
) -> None:
    """Copy [1, 1, C, head_dim] TILE_LAYOUT tensor directly into dst_paged at row offset pos0 on device.

    Requires pos0 % 32 == 0 and C % 32 == 0 and head_dim % 32 == 0.
    Works for BF16 (2048 B/tile) and FP32 (4096 B/tile) interleaved DRAM tensors.
    """
    assert pos0 % 32 == 0 and C % 32 == 0 and head_dim % 32 == 0, (
        f"Requires tile alignment: pos0={pos0}, C={C}, head_dim={head_dim}"
    )
    if int(src.shape[-1]) != head_dim or int(dst_paged.shape[-1]) != head_dim:
        # The kernel counts tiles, so a wrong width would write to other rows, which can belong to other users.
        raise ValueError(f"head_dim={head_dim} does not match {tuple(src.shape)} -> {tuple(dst_paged.shape)}")
    Wt = head_dim // 32
    Ht = C // 32
    total_tiles = Ht * Wt
    dst_tile_offset = (pos0 // 32) * Wt
    is_fp32 = (src.dtype == ttnn.float32)
    tile_bytes = 4096 if is_fp32 else 2048
    cb_df = ttnn.float32 if is_fp32 else ttnn.bfloat16

    device = src.device()
    all_cores = _build_grid_cores(device)
    n_cores = min(len(all_cores), total_tiles)
    active_cores = all_cores[:n_cores]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in active_cores])

    src_addr = src.buffer_address()
    dst_addr = dst_paged.buffer_address()

    rt_args = []
    base = total_tiles // n_cores
    rem = total_tiles % n_cores
    cur = 0
    for idx, c in enumerate(active_cores):
        cnt = base + (1 if idx < rem else 0)
        rt_args.append((c, [src_addr, dst_addr, cur, cur + cnt, dst_tile_offset, tile_bytes]))
        cur += cnt

    ct_args = (
        ttnn.TensorAccessorArgs(src).get_compile_time_args()
        + ttnn.TensorAccessorArgs(dst_paged).get_compile_time_args()
    )

    cb_buf = ttnn.CBDescriptor(
        total_size=8 * tile_bytes,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=cb_df, page_size=tile_bytes)],
    )
    k_brisc = ttnn.KernelDescriptor(
        kernel_source=KERNEL_PATH,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct_args,
        runtime_args=rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k_brisc], semaphores=[], cbs=[cb_buf])
    ttnn.generic_op([src, dst_paged], prog)
