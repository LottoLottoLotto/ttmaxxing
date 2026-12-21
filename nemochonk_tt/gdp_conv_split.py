"""Python wrapper for Lever P3c 1-launch all-core fused causal conv1d + SiLU + Q/K/V split (`nemochonk_gdp_conv_silu_split.cpp`)."""
from __future__ import annotations

from pathlib import Path
import ttnn
from nemochonk_tt.ops import ttmx_v86_defines

KERNEL_PATH = str(Path(__file__).resolve().parent / "kernels" / "nemochonk_gdp_conv_silu_split.cpp")


def _build_grid_cores(device):
    g = device.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


def run_gdp_conv_silu_split(
    qkvg: ttnn.Tensor,       # [1, 1, M, 4608]   BF16 TILE
    prev_tile: ttnn.Tensor,  # [1, 1, 32, 4224]  BF16 TILE (rows 29..31 = 3-row history)
    conv_w: ttnn.Tensor,     # [1, 1, 128, 4224] BF16 TILE (4 tile-rows broadcast)
    q_out: ttnn.Tensor,      # [1, 6, M, 128]    FP32 TILE
    k_out: ttnn.Tensor,      # [1, 6, M*3, 128]  FP32 TILE
    v_out: ttnn.Tensor,      # [1, 6, M*3, 64]   FP32 TILE
    *,
    M: int,
) -> None:
    assert M % 32 == 0 and M >= 32
    Mt = M // 32
    device = qkvg.device()
    all_cores = _build_grid_cores(device)

    # 60 channel groups: Q (24) on cores 0..23, K/V (36 x 2 strips = 72) on cores 24..95 -> 1 unit/core, zero CB wrap!
    units = []
    for g in range(24):
        units.append((g, 0, Mt))
    strips_kv = 2 if Mt >= 2 else 1
    for g in range(24, 60):
        for s in range(strips_kv):
            b0 = (Mt * s) // strips_kv
            b1 = (Mt * (s + 1)) // strips_kv
            if b1 > b0:
                units.append((g, b0, b1))

    n_cores = min(len(all_cores), len(units))
    cores = all_cores[:n_cores]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

    addr_qkvg = qkvg.buffer_address()
    addr_prev = prev_tile.buffer_address()
    addr_cw = conv_w.buffer_address()
    addr_q = q_out.buffer_address()
    addr_k = k_out.buffer_address()
    addr_v = v_out.buffer_address()

    rt_ncrisc, rt_brisc, rt_trisc = [], [], []
    per_core = [[] for _ in range(n_cores)]
    for i, u in enumerate(units):
        per_core[i % n_cores].append(u)

    for idx, c in enumerate(cores):
        cu = per_core[idx]
        flat_u = []
        for g, b0, b1 in cu:
            flat_u.extend([g, b0, b1])
        rt_ncrisc.append((c, [len(cu), Mt, addr_qkvg, addr_prev, addr_cw] + flat_u))
        rt_brisc.append((c, [len(cu), Mt, addr_q, addr_k, addr_v] + flat_u))
        rt_trisc.append((c, [len(cu)] + flat_u))

    ct_ncrisc = (
        ttnn.TensorAccessorArgs(qkvg).get_compile_time_args()
        + ttnn.TensorAccessorArgs(prev_tile).get_compile_time_args()
        + ttnn.TensorAccessorArgs(conv_w).get_compile_time_args()
    )
    ct_brisc = (
        ttnn.TensorAccessorArgs(q_out).get_compile_time_args()
        + ttnn.TensorAccessorArgs(k_out).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_out).get_compile_time_args()
    )

    cbs = [
        ttnn.CBDescriptor(total_size=12 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)]),
        ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)]),
        ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=2048)]),
        ttnn.CBDescriptor(total_size=6 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=24, data_format=ttnn.float32, page_size=4096)]),
        ttnn.CBDescriptor(total_size=3 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=25, data_format=ttnn.float32, page_size=4096)]),
    ]

    k_ncrisc = ttnn.KernelDescriptor(
        kernel_source=KERNEL_PATH,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct_ncrisc,
        runtime_args=rt_ncrisc,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_brisc = ttnn.KernelDescriptor(
        kernel_source=KERNEL_PATH,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct_brisc,
        runtime_args=rt_brisc,
        config=ttnn.WriterConfigDescriptor(),
    )
    comp_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
        dst_full_sync_en=False,
    )
    k_trisc = ttnn.KernelDescriptor(
        kernel_source=KERNEL_PATH,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=[],
        runtime_args=rt_trisc,
        defines=ttmx_v86_defines(),
            config=comp_cfg,
    )

    prog = ttnn.ProgramDescriptor(
        kernels=[k_ncrisc, k_brisc, k_trisc],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([qkvg, prev_tile, conv_w, q_out, k_out, v_out], prog)
