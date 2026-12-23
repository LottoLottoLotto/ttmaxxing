"""Python wrapper for Lever P2b 1-launch 12-core fused FP32 WY state scan (`nemochonk_wy_scan.cpp`)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import ttnn
from ttmx.blocks.ops import ttmx_v86_defines

KERNEL_PATH = str(Path(__file__).resolve().parent / "src" / "nemochonk_wy_scan.cpp")


def _build_grid_cores(device):
    g = device.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


def run_wy_scan_fused(
    U: ttnn.Tensor,            # [H_local, nb, L, Dv] FP32 TILE, or [U | W] as [H_local, nb, L, Dv + Dk]
    W: Optional[ttnn.Tensor],  # [H_local, nb, L, Dk] FP32 TILE, or None when U holds both
    q_decay: ttnn.Tensor,      # [H_local, nb, B, Dk] FP32 TILE
    intra: ttnn.Tensor,        # [H_local, nb, B, L]  FP32 TILE
    k_dec_t: ttnn.Tensor,      # [H_local, nb, Dk, L] FP32 TILE
    g_last_exp: ttnn.Tensor,   # [H_local, nb, 1, 1]  FP32 TILE
    S_in: ttnn.Tensor,         # [1, H_local, Dk, Dv] FP32 TILE
    O_out: ttnn.Tensor,        # [H_local, nb, B, Dv] FP32 TILE (pre-allocated)
    S_out: ttnn.Tensor,        # [1, H_local, Dk, Dv] FP32 TILE (pre-allocated)
    *,
    H_local: int = 6,
    nb: int,
    B: int,
    L: int,
) -> None:
    """Run 1-launch 12-core fused FP32 WY scan on device (S stays in L1 across all nb blocks)."""
    assert B % 32 == 0 and L % 32 == 0
    Bt = B // 32
    Lt = L // 32
    Dkt, Dvt = 4, 2
    n_cores = H_local * Dvt
    inputs = [U, q_decay, intra, k_dec_t, g_last_exp, S_in]
    if W is None:
        W = U
        u_stride = w_stride = Dvt + Dkt
        w_col0 = Dvt
    else:
        inputs.insert(1, W)
        u_stride, w_stride, w_col0 = Dvt, Dkt, 0

    device = U.device()
    cores = _build_grid_cores(device)[:n_cores]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

    addr_U = U.buffer_address()
    addr_W = W.buffer_address()
    addr_qd = q_decay.buffer_address()
    addr_intra = intra.buffer_address()
    addr_kdec = k_dec_t.buffer_address()
    addr_gl = g_last_exp.buffer_address()
    addr_Sin = S_in.buffer_address()
    addr_Oout = O_out.buffer_address()
    addr_Sout = S_out.buffer_address()

    rt_ncrisc, rt_brisc, rt_trisc = [], [], []
    for idx, c in enumerate(cores):
        h = idx // Dvt
        dv = idx % Dvt
        rt_ncrisc.append((c, [
            h, dv, nb, Bt, Lt, addr_U, addr_W, addr_qd, addr_intra, addr_kdec, addr_gl, addr_Sin,
            u_stride, w_stride, w_col0,
        ]))
        rt_brisc.append((c, [h, dv, nb, Bt, addr_Oout, addr_Sout]))
        rt_trisc.append((c, [nb, Bt, Lt]))

    ct_ncrisc = (
        ttnn.TensorAccessorArgs(U).get_compile_time_args()
        + ttnn.TensorAccessorArgs(W).get_compile_time_args()
        + ttnn.TensorAccessorArgs(q_decay).get_compile_time_args()
        + ttnn.TensorAccessorArgs(intra).get_compile_time_args()
        + ttnn.TensorAccessorArgs(k_dec_t).get_compile_time_args()
        + ttnn.TensorAccessorArgs(g_last_exp).get_compile_time_args()
        + ttnn.TensorAccessorArgs(S_in).get_compile_time_args()
    )
    ct_brisc = (
        ttnn.TensorAccessorArgs(O_out).get_compile_time_args()
        + ttnn.TensorAccessorArgs(S_out).get_compile_time_args()
    )

    tb = 4096
    cb_specs = [
        (0, 4),
        (1, Lt * 4),
        (2, Lt),
        (3, Bt * 4),
        (4, Bt * Lt),
        (5, 4 * Lt),
        (6, 1),
        (16, 4),
        (17, 4),
        (18, Lt),
        (19, 4),
        (20, 4),
        (21, Bt),
        (24, Bt),
        (25, 4),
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
    fp32_dest_cbs = {0, 2, 6, 16, 17, 19, 21}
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
    ttnn.generic_op(inputs + [O_out, S_out], prog)
