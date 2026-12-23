"""D2: Fused Wide-Residual Write + Read-Mix + Exact FP32 RMSNorm -> BF16 Kernel.

Replaces 101 x (wide_read_tt + exact_rmsnorm = 13 ops, 11.85 ms) + 72 x (wide_write_tt = 9 ops, 5.30 ms)
= 1,961 stock launches (17.15 ms) with 73 single-launch fused FP32 kernels (~1.1 ms)!

Supports:
  - do_write=False/True: optionally updates S0, S1, S2 in-place in 32-bit IEEE FP32
  - num_outs=1 or 2: computes out0 (and optional shortcut out1) in a single pass
  - M=1..32 rows bit-exact across M=1, M=2, M=4
  - Zero device allocations inside run() when output buffers are pre-allocated.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional, Sequence

import ttnn
from ttmx.blocks.ops import env_flag, ttmx_v86_defines

from ttmx.kernels.k1_moe import _CachedProgram

_KERNELS_DIR = Path(__file__).resolve().parent / "src"
_READER = _KERNELS_DIR / "nemochonk_wide_rmsnorm_reader.cpp"
_COMPUTE = _KERNELS_DIR / "nemochonk_wide_rmsnorm_compute.cpp"
_WRITER = _KERNELS_DIR / "nemochonk_wide_rmsnorm_writer.cpp"

# TTMX_FAST_NORMS: the same bits, with the sums on the SFPU instead of in soft floats on the RISC cores
_FAST = tuple(_KERNELS_DIR / f"nemochonk_wide_norm_{part}.cpp" for part in ("reader", "compute", "writer"))

_FP32_TILE_BYTES = 4096
_BF16_TILE_BYTES = 2048


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _is_dram(t: ttnn.Tensor) -> int:
    return 1 if t.memory_config().buffer_type == ttnn.BufferType.DRAM else 0


class NemoChonkWideRMSNorm:
    """Fused 16-core (8x2) FP32 wide-residual write + read-mix + exact RMSNorm -> BF16."""

    def __init__(
        self,
        device,
        *,
        dim: int = 3072,
        rows: int = 1,
        do_write: bool = False,
        num_outs: int = 1,
        eps: float = 1e-5,
        grid_x: int = 8,
        grid_y: int = 4,
        out_fp32: bool = False,
        fast: Optional[bool] = None,
    ):
        assert dim % 32 == 0
        total_tiles = dim // 32
        num_cores = grid_x * grid_y
        assert total_tiles % num_cores == 0, f"dim/32={total_tiles} must divide by {num_cores}"
        assert 1 <= rows <= 32
        assert num_outs in (1, 2)

        self.device = device
        self.dim = dim
        self.rows = rows
        self.do_write = bool(do_write)
        self.num_outs = num_outs
        self.eps = float(eps)
        self.inv_dim_bits = _f32_bits(1.0 / float(dim))
        self.eps_bits = _f32_bits(self.eps)
        self.tiles_per_core = total_tiles // num_cores
        self.num_cores = num_cores
        self.grid_x = grid_x
        self.grid_y = grid_y
        self.out_fp32 = bool(out_fp32)
        self.fast = env_flag("TTMX_FAST_NORMS") if fast is None else bool(fast)
        if self.fast and (num_cores % 4 or num_cores > 32):
            raise ValueError(f"TTMX_FAST_NORMS adds the cores in groups of 4 and has room for 32, got {num_cores}")

        self.cores = [ttnn.CoreCoord(x, y) for y in range(grid_y) for x in range(grid_x)]
        self.core_range_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))]
        )
        # Worker NOC coordinates (identical on all 4 chips for logical (0,0)..(grid_x-1,grid_y-1))
        c0_noc = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        c1_noc = device.worker_core_from_logical_core(ttnn.CoreCoord(grid_x - 1, grid_y - 1))
        self.red_x, self.red_y = int(c0_noc.x), int(c0_noc.y)
        self.mc_x0 = min(int(c0_noc.x), int(c1_noc.x))
        self.mc_y0 = min(int(c0_noc.y), int(c1_noc.y))
        self.mc_x1 = max(int(c0_noc.x), int(c1_noc.x))
        self.mc_y1 = max(int(c0_noc.y), int(c1_noc.y))

        self._cache = _CachedProgram()

    def _build(
        self,
        s0, s1, s2, delta, w0, w1, out0, out1,
        scalar_bits: tuple[int, ...],
        out0_tile_offset: int = 0,
    ):
        cs = self.core_range_set
        nt = self.tiles_per_core
        do_w = 1 if self.do_write else 0
        no = self.num_outs
        M = self.rows
        n_sc = (6 if do_w else 0) + (6 if no == 2 else 3)

        tile32 = ttnn.TileDescriptor(ttnn.Tile((32, 32)))

        def _cb_f32(idx: int, pages: int) -> ttnn.CBDescriptor:
            return ttnn.CBDescriptor(
                total_size=pages * _FP32_TILE_BYTES,
                core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(idx, ttnn.float32, _FP32_TILE_BYTES, tile32)],
            )

        def _cb_bf16(idx: int, pages: int) -> ttnn.CBDescriptor:
            return ttnn.CBDescriptor(
                total_size=pages * _BF16_TILE_BYTES,
                core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(idx, ttnn.bfloat16, _BF16_TILE_BYTES, tile32)],
            )

        cbs = [
            _cb_f32(0, nt),       # cb_s0
            _cb_f32(1, nt),       # cb_s1
            _cb_f32(2, nt),       # cb_s2
            _cb_f32(4, nt),       # cb_w0
            _cb_f32(6, n_sc),     # cb_sc
            _cb_f32(7, 1),        # cb_inv (multicast target)
            _cb_f32(19, nt),      # cb_x
            _cb_f32(20, 1),       # cb_sq
            _cb_f32(21, 1),       # cb_gather (BRISC scratch); fast: cb_partial (all cores' sums on the first core)
            _cb_f32(22, 1),       # cb_inv_src (BRISC scratch)
            _cb_f32(24, nt) if self.out_fp32 else _cb_bf16(24, nt),  # cb_out0
        ]
        if self.fast:
            cbs.append(_cb_f32(23, 1))  # cb_mean (first core)
        if do_w:
            cbs.extend([
                _cb_f32(3, nt),   # cb_delta
                _cb_f32(16, nt),  # cb_s0_out
                _cb_f32(17, nt),  # cb_s1_out
                _cb_f32(18, nt),  # cb_s2_out
            ])
        if no == 2:
            cbs.extend([
                _cb_f32(5, nt),   # cb_w1
                _cb_f32(25, nt) if self.out_fp32 else _cb_bf16(25, nt),  # cb_out1
            ])

        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=cs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_type=ttnn.CoreType.WORKER, core_ranges=cs, initial_value=1),
        ]

        r_ct = [
            nt, do_w, no, M,
            _is_dram(s0), _is_dram(s1), _is_dram(s2), _is_dram(delta), _is_dram(w0), _is_dram(w1),
        ]
        r_common = [
            s0.buffer_address(), s1.buffer_address(), s2.buffer_address(),
            delta.buffer_address(), w0.buffer_address(), w1.buffer_address(),
            *scalar_bits,
        ]
        reader = ttnn.KernelDescriptor(
            kernel_source=str(_FAST[0] if self.fast else _READER),
            core_ranges=cs,
            compile_time_args=r_ct,
            runtime_args=[(core, [cid] + r_common) for cid, core in enumerate(self.cores)],
            config=ttnn.ReaderConfigDescriptor(),
        )

        # UnpackToDestFp32 on all FP32 CBs!
        fp32_cbs = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21}
        unpack_modes = [
            ttnn.UnpackToDestMode.UnpackToDestFp32 if i in fp32_cbs else ttnn.UnpackToDestMode.Default
            for i in range(64)
        ]
        comp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        comp_cfg.unpack_to_dest_mode = unpack_modes
        compute = ttnn.KernelDescriptor(
            kernel_source=str(_FAST[1] if self.fast else _COMPUTE),
            core_ranges=cs,
            compile_time_args=[nt, do_w, no, 1 if self.out_fp32 else 0, *((M, self.num_cores) if self.fast else ())],
            runtime_args=(
                [(core, [cid, self.inv_dim_bits, self.eps_bits]) for cid, core in enumerate(self.cores)] if self.fast else []),
            defines=ttmx_v86_defines(),
            config=comp_cfg,
        )

        w_ct = [
            nt, do_w, no, M, self.num_cores,
            _is_dram(s0), _is_dram(s1), _is_dram(s2), _is_dram(out0), _is_dram(out1),
            1 if self.out_fp32 else 0,
        ]
        w_common = [
            self.red_x, self.red_y,
            self.mc_x0, self.mc_y0, self.mc_x1, self.mc_y1,
            s0.buffer_address(), s1.buffer_address(), s2.buffer_address(),
            out0.buffer_address(), out1.buffer_address(),
            *(() if self.fast else (self.inv_dim_bits, self.eps_bits)), int(out0_tile_offset),
        ]
        writer = ttnn.KernelDescriptor(
            kernel_source=str(_FAST[2] if self.fast else _WRITER),
            core_ranges=cs,
            compile_time_args=w_ct,
            runtime_args=[(core, [cid] + w_common) for cid, core in enumerate(self.cores)],
            config=ttnn.WriterConfigDescriptor(),
        )

        return ttnn.ProgramDescriptor(kernels=[reader, compute, writer], cbs=cbs, semaphores=sems)

    def run(
        self,
        streams: Sequence[ttnn.Tensor],
        w0: ttnn.Tensor,
        out0: ttnn.Tensor,
        r0_facs: Sequence[float],
        *,
        delta: Optional[ttnn.Tensor] = None,
        write_facs: Optional[tuple[Sequence[float], Sequence[float]]] = None,
        w1: Optional[ttnn.Tensor] = None,
        out1: Optional[ttnn.Tensor] = None,
        r1_facs: Optional[Sequence[float]] = None,
        out0_tile_offset: int = 0,
    ):
        s0, s1, s2 = streams
        d_arg = delta if delta is not None else s0
        w1_arg = w1 if w1 is not None else w0
        o1_arg = out1 if out1 is not None else out0

        if self.do_write:
            assert delta is not None and write_facs is not None
            ws, rets = write_facs
            ret_bits = [_f32_bits(rets[0]), _f32_bits(rets[1]), _f32_bits(rets[2])]
            ws_bits = [_f32_bits(ws[0]), _f32_bits(ws[1]), _f32_bits(ws[2])]
        else:
            ret_bits = [0, 0, 0]
            ws_bits = [0, 0, 0]

        r0_bits = [_f32_bits(r0_facs[0]), _f32_bits(r0_facs[1]), _f32_bits(r0_facs[2])]
        if self.num_outs == 2:
            assert w1 is not None and out1 is not None and r1_facs is not None
            r1_bits = [_f32_bits(r1_facs[0]), _f32_bits(r1_facs[1]), _f32_bits(r1_facs[2])]
        else:
            r1_bits = [0, 0, 0]

        scalar_bits = tuple(ret_bits + ws_bits + r0_bits + r1_bits)
        tensors = [s0, s1, s2, d_arg, w0, w1_arg, out0, o1_arg]
        # Note: key cache on tensors, scalar_bits, and out0_tile_offset!
        key = (
            tuple((int(t.buffer_address()), tuple(t.padded_shape), str(t.memory_config())) for t in tensors),
            scalar_bits,
            int(out0_tile_offset),
        )
        if not hasattr(self, "_prog_map"):
            self._prog_map = {}
        if key not in self._prog_map:
            self._prog_map[key] = self._build(*tensors, scalar_bits=scalar_bits, out0_tile_offset=out0_tile_offset)
        ttnn.generic_op(tensors, self._prog_map[key])
        return (out0, out1) if self.num_outs == 2 else out0
