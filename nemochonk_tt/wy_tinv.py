"""Python wrapper for Lever P2c 1-launch all-core exact FP32 block-triangular inverse T = (I + N)^-1."""
from __future__ import annotations

from pathlib import Path
import ttnn
from nemochonk_tt.ops import ttmx_v86_defines

KERNEL_PATH = str(Path(__file__).resolve().parent / "kernels" / "nemochonk_wy_tinv.cpp")


def _build_grid_cores(device):
    g = device.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


def run_wy_tinv_fused(
    N: ttnn.Tensor,      # [H_local, nb, L, L] FP32 TILE
    T_out: ttnn.Tensor,  # [H_local, nb, L, L] FP32 TILE (pre-allocated)
    *,
    H_local: int = 6,
    nb: int,
    L: int,
) -> None:
    """Invert (I + N) for all H_local * nb independent LxL strictly lower-triangular FP32 matrices on device."""
    assert L % 32 == 0 and L >= 64
    Lt = L // 32
    n_mats = H_local * nb
    n_off = (Lt * (Lt - 1)) // 2
    n_tri = (Lt * (Lt + 1)) // 2

    device = N.device()
    all_cores = _build_grid_cores(device)
    n_cores = min(len(all_cores), n_mats)
    cores = all_cores[:n_cores]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

    addr_N = N.buffer_address()
    addr_Tout = T_out.buffer_address()

    rt_ncrisc, rt_brisc, rt_trisc = [], [], []
    base = n_mats // n_cores
    rem = n_mats % n_cores
    cur = 0
    for idx, c in enumerate(cores):
        cnt = base + (1 if idx < rem else 0)
        rt_ncrisc.append((c, [cur, cur + cnt, Lt, addr_N]))
        rt_brisc.append((c, [cur, cur + cnt, Lt, addr_Tout]))
        rt_trisc.append((c, [cur, cur + cnt, Lt]))
        cur += cnt

    ct_ncrisc = ttnn.TensorAccessorArgs(N).get_compile_time_args()
    ct_brisc = ttnn.TensorAccessorArgs(T_out).get_compile_time_args()

    tb = 4096
    cb_specs = [
        (0, Lt),
        (1, max(n_off, 1)),
        (2, 6),
        (3, Lt),
        (4, Lt),
        (16, n_tri),
        (17, 1),
        (18, 2),
        (19, 2),
        (20, 1),
        (21, 1),
        (24, n_tri),
        (25, 1),
    ]
    cbs = [
        ttnn.CBDescriptor(
            total_size=nt * tb,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=tb)],
        )
        for idx, nt in cb_specs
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
    fp32_dest_cbs = {0, 2, 3, 17, 18}
    comp_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
        dst_full_sync_en=False,
    )
    comp_cfg.unpack_to_dest_mode = [
        ttnn.UnpackToDestMode.UnpackToDestFp32 if i in fp32_dest_cbs else ttnn.UnpackToDestMode.Default
        for i in range(64)
    ]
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
    ttnn.generic_op([N, T_out], prog)
