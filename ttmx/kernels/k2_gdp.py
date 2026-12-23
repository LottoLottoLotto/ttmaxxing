"""K2/K3: Fused True-FP32 GDP Recurrence Kernel (T=1 decode, T=2/4 verify with snapshots, T=C chunked prefill).

Uses 1 Tensix core per local head (rectangular Hx1 core range: (0,0)..(H-1,0)).
All state S updates (decay and 3x Householder) stay in 32-bit IEEE FP32 inside L1 SRAM across all T steps.
Zero device allocations inside run() when output & snapshot buffers are pre-allocated.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional

import ttnn
from ttmx.blocks.ops import ttmx_v86_defines

from ttmx.kernels.k1_moe import _CachedProgram

_KERNELS_DIR = Path(__file__).resolve().parent / "src"
_READER_KERNEL = _KERNELS_DIR / "nemochonk_gdp_reader.cpp"
_COMPUTE_KERNEL = _KERNELS_DIR / "nemochonk_gdp_compute.cpp"
_WRITER_KERNEL = _KERNELS_DIR / "nemochonk_gdp_writer.cpp"
_CONV_READER_KERNEL = _KERNELS_DIR / "nemochonk_gdp_conv_reader.cpp"
_CONV_COMPUTE_KERNEL = _KERNELS_DIR / "nemochonk_gdp_conv_compute.cpp"
_CONV_WRITER_KERNEL = _KERNELS_DIR / "nemochonk_gdp_conv_writer.cpp"
_CONV_L2_COMPUTE_KERNEL = _KERNELS_DIR / "nemochonk_gdp_conv_l2_compute.cpp"
_CONV_L2_WRITER_KERNEL = _KERNELS_DIR / "nemochonk_gdp_conv_l2_writer.cpp"
_FUSED_READER_KERNEL = _KERNELS_DIR / "nemochonk_gdp_fused_reader.cpp"
_FUSED_COMPUTE_KERNEL = _KERNELS_DIR / "nemochonk_gdp_fused_compute.cpp"
_FUSED_WRITER_KERNEL = _KERNELS_DIR / "nemochonk_gdp_fused_writer.cpp"
_SUPER_READER_KERNEL = _KERNELS_DIR / "nemochonk_gdp_super_reader.cpp"
_SUPER_COMPUTE_KERNEL = _KERNELS_DIR / "nemochonk_gdp_super_compute.cpp"
_SUPER_WRITER_KERNEL = _KERNELS_DIR / "nemochonk_gdp_super_writer.cpp"

_FP32_TILE_BYTES = 4096
_BF16_TILE_BYTES = 2048


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _is_dram(t: ttnn.Tensor) -> int:
    return 1 if t.memory_config().buffer_type == ttnn.BufferType.DRAM else 0


class NemoChonkGDPRecurrence:
    """Fused FP32 3-Householder GDP recurrence for T steps on H local heads (1 core/head)."""

    def __init__(
        self,
        device,
        *,
        num_heads: int = 6,
        dk: int = 128,
        dv: int = 64,
        nh: int = 3,
        steps: int = 1,
        save_snaps: bool = False,
    ):
        assert dk % 32 == 0 and dv % 32 == 0
        assert nh == 3, "NemoChonk GDP uses num_householder=3"
        assert num_heads >= 1 and num_heads <= 11
        self.device = device
        self.num_heads = num_heads
        self.dk = dk
        self.dv = dv
        self.dk_tiles = dk // 32
        self.dv_tiles = dv // 32
        self.s_tiles = self.dk_tiles * self.dv_tiles
        self.nh = nh
        self.steps = steps
        self.save_snaps = bool(save_snaps and steps > 1)
        self.cores = [ttnn.CoreCoord(h, 0) for h in range(num_heads)]
        self.core_range_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_heads - 1, 0))]
        )
        self._cache = _CachedProgram()

    def _build(self, q, k, v, exp_g, beta, state_S, out, snaps_S):
        cs = self.core_range_set
        dkt = self.dk_tiles
        dvt = self.dv_tiles
        st = self.s_tiles
        nh = self.nh
        T = self.steps
        save = 1 if self.save_snaps else 0

        tile32 = ttnn.TileDescriptor(ttnn.Tile((32, 32)))

        def _cb(idx: int, pages: int) -> ttnn.CBDescriptor:
            return ttnn.CBDescriptor(
                total_size=pages * _FP32_TILE_BYTES,
                core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(idx, ttnn.float32, _FP32_TILE_BYTES, tile32)],
            )

        cbs = [
            _cb(0, st),             # cb_S_in
            _cb(1, 2 * dkt),        # cb_q (double-buffered)
            _cb(2, nh * dkt),       # cb_k
            _cb(3, nh * dvt),       # cb_v
            _cb(4, 2),              # cb_g (double-buffered)
            _cb(5, nh),             # cb_beta
            _cb(16, st),            # cb_S_a
            _cb(17, st),            # cb_S_b
            _cb(18, dvt),           # cb_vpred
            _cb(19, dvt),           # cb_delta
            _cb(20, dkt),           # cb_kt
            _cb(21, st),            # cb_upd
            _cb(23, st),            # cb_S_mm (Default unpack for matmul_tiles)
            _cb(24, 2 * dvt),       # cb_out (double-buffered)
            _cb(25, st),            # cb_S_out
            _cb(26, dvt),           # cb_ostage (writer L1 tile staging)
        ]

        r_ct = [dkt, dvt, nh, T, _is_dram(q), _is_dram(k), _is_dram(v), _is_dram(exp_g), _is_dram(beta), _is_dram(state_S)]
        r_addrs = [q.buffer_address(), k.buffer_address(), v.buffer_address(), exp_g.buffer_address(), beta.buffer_address(), state_S.buffer_address()]
        reader = ttnn.KernelDescriptor(
            kernel_source=str(_READER_KERNEL),
            core_ranges=cs,
            compile_time_args=r_ct,
            runtime_args=[(core, [h] + r_addrs) for h, core in enumerate(self.cores)],
            config=ttnn.ReaderConfigDescriptor(),
        )

        # UnpackToDestFp32 on ALL pure-SFPU/copy_tile CBs (keeps all 23 bits of FP32 mantissa in state S!)
        # Matmul operand CBs (1, 2, 19, 20, 23) stay Default.
        fp32_dest_cbs = {0, 3, 4, 5, 16, 17, 18, 21}
        unpack_modes = [
            ttnn.UnpackToDestMode.UnpackToDestFp32 if i in fp32_dest_cbs else ttnn.UnpackToDestMode.Default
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
            kernel_source=str(_COMPUTE_KERNEL),
            core_ranges=cs,
            compile_time_args=[dkt, dvt, nh, T, save],
            runtime_args=[],
            defines=ttmx_v86_defines(),
            config=comp_cfg,
        )

        w_ct = [dkt, dvt, T, save, _is_dram(out), _is_dram(state_S), _is_dram(snaps_S)]
        w_addrs = [out.buffer_address(), state_S.buffer_address(), snaps_S.buffer_address()]
        writer = ttnn.KernelDescriptor(
            kernel_source=str(_WRITER_KERNEL),
            core_ranges=cs,
            compile_time_args=w_ct,
            runtime_args=[(core, [h, self.num_heads] + w_addrs) for h, core in enumerate(self.cores)],
            config=ttnn.WriterConfigDescriptor(),
        )

        return ttnn.ProgramDescriptor(kernels=[reader, compute, writer], cbs=cbs)

    def run(
        self,
        q: ttnn.Tensor,
        k: ttnn.Tensor,
        v: ttnn.Tensor,
        exp_g: ttnn.Tensor,
        beta: ttnn.Tensor,
        state_S: ttnn.Tensor,
        out: ttnn.Tensor,
        snaps_S: Optional[ttnn.Tensor] = None,
    ) -> ttnn.Tensor:
        snap_arg = snaps_S if snaps_S is not None else state_S
        tensors = [q, k, v, exp_g, beta, state_S, out, snap_arg]
        self._cache.run(tensors, lambda: self._build(*tensors))
        return out


def pack_conv_weights_for_k2(
    q_cw: "torch.Tensor",
    k_cw: "torch.Tensor",
    v_cw: "torch.Tensor",
    num_heads_total: int = 24,
    dk: int = 128,
    dv: int = 64,
    nh: int = 3,
) -> "torch.Tensor":
    """Pack [C, 4] q/k/v conv weights into [1, H_total, 128, 32] FP32 (4 tiles per head, rows 0..21)."""
    import torch

    dkt = dk // 32
    dvt = dv // 32
    assert dkt + nh * dkt + nh * dvt <= 32
    # q_cw: [H*dk, 4], k_cw: [H*nh*dk, 4], v_cw: [H*nh*dv, 4]
    qh = q_cw.float().view(num_heads_total, dkt, 32, 4)
    kh = k_cw.float().view(num_heads_total, nh * dkt, 32, 4)
    vh = v_cw.float().view(num_heads_total, nh * dvt, 32, 4)
    out = torch.zeros((1, num_heads_total, 4, 32, 32), dtype=torch.float32)
    r0 = 0
    r1 = dkt
    r2 = r1 + nh * dkt
    r3 = r2 + nh * dvt
    for tap in range(4):
        out[0, :, tap, r0:r1, :] = qh[:, :, :, tap]
        out[0, :, tap, r1:r2, :] = kh[:, :, :, tap]
        out[0, :, tap, r2:r3, :] = vh[:, :, :, tap]
    return out.reshape(1, num_heads_total, 128, 32).contiguous()


class NemoChonkGDPConv:
    """Fused FP32 causal conv1d (k=4) + SiLU for (q, k[0..2], v[0..2]) on H local heads (1 core/head)."""

    def __init__(
        self,
        device,
        *,
        num_heads: int = 6,
        dk: int = 128,
        dv: int = 64,
        nh: int = 3,
        steps: int = 1,
        save_snaps: bool = False,
    ):
        assert dk % 32 == 0 and dv % 32 == 0
        self.device = device
        self.num_heads = num_heads
        self.dk_tiles = dk // 32
        self.dv_tiles = dv // 32
        self.nh = nh
        self.steps = steps
        self.save_snaps = bool(save_snaps and steps > 1)
        # qkvg columns: H*dk + H*nh*dk + H*nh*dv + H*dv (gate)
        self.qkvg_nt = num_heads * ((1 + nh) * self.dk_tiles + (1 + nh) * self.dv_tiles)
        self.cores = [ttnn.CoreCoord(h, 0) for h in range(num_heads)]
        self.core_range_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_heads - 1, 0))]
        )
        self._cache = _CachedProgram()

    def _build(self, qkvg, conv_w, conv_state, q_c, k_c, v_c, conv_snaps):
        cs = self.core_range_set
        dkt = self.dk_tiles
        dvt = self.dv_tiles
        nh = self.nh
        T = self.steps
        save = 1 if self.save_snaps else 0

        tile32 = ttnn.TileDescriptor(ttnn.Tile((32, 32)))

        def _cb(idx: int, pages: int) -> ttnn.CBDescriptor:
            return ttnn.CBDescriptor(
                total_size=pages * _FP32_TILE_BYTES,
                core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(idx, ttnn.float32, _FP32_TILE_BYTES, tile32)],
            )

        cbs = [
            _cb(0, 4),          # cb_w
            _cb(1, 3),          # cb_st_in
            _cb(2, 2),          # cb_x (double-buffered)
            _cb(16, 1),         # cb_b0
            _cb(17, 1),         # cb_b1
            _cb(18, 1),         # cb_b2
            _cb(19, 1),         # cb_tmp
            _cb(24, 2),         # cb_y (double-buffered)
            _cb(25, 3),         # cb_st_out
            _cb(26, dkt),       # q_stg
            _cb(27, dkt),       # k_stg
            _cb(28, dvt),       # v_stg
        ]

        r_ct = [self.num_heads, dkt, dvt, nh, T, self.qkvg_nt, _is_dram(qkvg), _is_dram(conv_w), _is_dram(conv_state)]
        r_addrs = [qkvg.buffer_address(), conv_w.buffer_address(), conv_state.buffer_address()]
        reader = ttnn.KernelDescriptor(
            kernel_source=str(_CONV_READER_KERNEL),
            core_ranges=cs,
            compile_time_args=r_ct,
            runtime_args=[(core, [h] + r_addrs) for h, core in enumerate(self.cores)],
            config=ttnn.ReaderConfigDescriptor(),
        )

        # ALL compute CBs are pure FP32 SFPU (UnpackToDestFp32 -> exact 23-bit mantissa!)
        fp32_dest_cbs = {0, 1, 2, 16, 17, 18, 19}
        comp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        comp_cfg.unpack_to_dest_mode = [
            ttnn.UnpackToDestMode.UnpackToDestFp32 if i in fp32_dest_cbs else ttnn.UnpackToDestMode.Default
            for i in range(64)
        ]
        compute = ttnn.KernelDescriptor(
            kernel_source=str(_CONV_COMPUTE_KERNEL),
            core_ranges=cs,
            compile_time_args=[T, save],
            runtime_args=[],
            defines=ttmx_v86_defines(),
            config=comp_cfg,
        )

        w_ct = [dkt, dvt, nh, T, save, _is_dram(q_c), _is_dram(k_c), _is_dram(v_c), _is_dram(conv_state), _is_dram(conv_snaps)]
        w_addrs = [q_c.buffer_address(), k_c.buffer_address(), v_c.buffer_address(), conv_state.buffer_address(), conv_snaps.buffer_address()]
        writer = ttnn.KernelDescriptor(
            kernel_source=str(_CONV_WRITER_KERNEL),
            core_ranges=cs,
            compile_time_args=w_ct,
            runtime_args=[(core, [h, self.num_heads] + w_addrs) for h, core in enumerate(self.cores)],
            config=ttnn.WriterConfigDescriptor(),
        )

        return ttnn.ProgramDescriptor(kernels=[reader, compute, writer], cbs=cbs)

    def run(
        self,
        qkvg: ttnn.Tensor,
        conv_w: ttnn.Tensor,
        conv_state: ttnn.Tensor,
        q_c: ttnn.Tensor,
        k_c: ttnn.Tensor,
        v_c: ttnn.Tensor,
        conv_snaps: Optional[ttnn.Tensor] = None,
    ):
        snap_arg = conv_snaps if conv_snaps is not None else conv_state
        tensors = [qkvg, conv_w, conv_state, q_c, k_c, v_c, snap_arg]
        self._cache.run(tensors, lambda: self._build(*tensors))
        return q_c, k_c, v_c


class NemoChonkGDPConvL2:
    """D3-GDP: Fused FP32 causal conv1d (k=4) + SiLU + exact IEEE-754 L2-norm on q & k[0..2]."""

    def __init__(
        self,
        device,
        *,
        num_heads: int = 6,
        dk: int = 128,
        dv: int = 64,
        nh: int = 3,
        steps: int = 1,
        save_snaps: bool = False,
        q_scale: float = 128.0 ** -0.5,
        l2_eps: float = 1e-6,
        qkvg_col_tiles: Optional[int] = None,
    ):
        assert dk % 32 == 0 and dv % 32 == 0
        self.device = device
        self.num_heads = num_heads
        self.dk_tiles = dk // 32
        self.dv_tiles = dv // 32
        self.nh = nh
        self.steps = steps
        self.save_snaps = bool(save_snaps and steps > 1)
        self.q_scale_bits = _f32_bits(q_scale)
        self.l2_eps_bits = _f32_bits(l2_eps)
        default_nt = num_heads * ((1 + nh) * self.dk_tiles + (1 + nh) * self.dv_tiles)
        self.qkvg_nt = qkvg_col_tiles if qkvg_col_tiles is not None else default_nt
        self.cores = [ttnn.CoreCoord(h, 0) for h in range(num_heads)]
        self.core_range_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_heads - 1, 0))]
        )
        self._cache = _CachedProgram()

    def _build(self, qkvg, conv_w, conv_state, q_c, k_c, v_c, conv_snaps):
        cs = self.core_range_set
        dkt, dvt, nh, T = self.dk_tiles, self.dv_tiles, self.nh, self.steps
        save = 1 if self.save_snaps else 0
        tile32 = ttnn.TileDescriptor(ttnn.Tile((32, 32)))

        def _cb(idx: int, pages: int) -> ttnn.CBDescriptor:
            return ttnn.CBDescriptor(
                total_size=pages * _FP32_TILE_BYTES,
                core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(idx, ttnn.float32, _FP32_TILE_BYTES, tile32)],
            )

        cbs = [
            _cb(0, 4), _cb(1, 3), _cb(2, 2),
            _cb(16, 1), _cb(17, 1), _cb(18, 1), _cb(19, 1), _cb(20, 1),
            _cb(24, 2), _cb(25, 3),
            _cb(26, dkt), _cb(27, dkt), _cb(28, dvt),
            _cb(29, 1), _cb(30, 1),
        ]

        r_ct = [self.num_heads, dkt, dvt, nh, T, self.qkvg_nt, _is_dram(qkvg), _is_dram(conv_w), _is_dram(conv_state)]
        r_addrs = [qkvg.buffer_address(), conv_w.buffer_address(), conv_state.buffer_address()]
        reader = ttnn.KernelDescriptor(
            kernel_source=str(_CONV_READER_KERNEL),
            core_ranges=cs,
            compile_time_args=r_ct,
            runtime_args=[(core, [h] + r_addrs) for h, core in enumerate(self.cores)],
            config=ttnn.ReaderConfigDescriptor(),
        )

        fp32_dest_cbs = {0, 1, 2, 16, 17, 18, 19, 20, 29, 30}
        comp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        comp_cfg.unpack_to_dest_mode = [
            ttnn.UnpackToDestMode.UnpackToDestFp32 if i in fp32_dest_cbs else ttnn.UnpackToDestMode.Default
            for i in range(64)
        ]
        compute = ttnn.KernelDescriptor(
            kernel_source=str(_CONV_L2_COMPUTE_KERNEL),
            core_ranges=cs,
            compile_time_args=[T, save],
            runtime_args=[],
            defines=ttmx_v86_defines(),
            config=comp_cfg,
        )

        w_ct = [dkt, dvt, nh, T, save, _is_dram(q_c), _is_dram(k_c), _is_dram(v_c), _is_dram(conv_state), _is_dram(conv_snaps)]
        w_addrs = [
            q_c.buffer_address(), k_c.buffer_address(), v_c.buffer_address(),
            conv_state.buffer_address(), conv_snaps.buffer_address(),
            self.q_scale_bits, self.l2_eps_bits,
        ]
        writer = ttnn.KernelDescriptor(
            kernel_source=str(_CONV_L2_WRITER_KERNEL),
            core_ranges=cs,
            compile_time_args=w_ct,
            runtime_args=[(core, [h, self.num_heads] + w_addrs) for h, core in enumerate(self.cores)],
            config=ttnn.WriterConfigDescriptor(),
        )
        return ttnn.ProgramDescriptor(kernels=[reader, compute, writer], cbs=cbs)

    def run(self, qkvg, conv_w, conv_state, q_c, k_c, v_c, conv_snaps=None):
        snap_arg = conv_snaps if conv_snaps is not None else conv_state
        tensors = [qkvg, conv_w, conv_state, q_c, k_c, v_c, snap_arg]
        self._cache.run(tensors, lambda: self._build(*tensors))
        return q_c, k_c, v_c


class NemoChonkGDPFusedRecurrence:
    """D3-GDP: Fused FP32 3-Householder recurrence + decay/beta + silu(gate)*o + exact RMSNorm -> RNE BF16."""

    def __init__(
        self,
        device,
        *,
        num_heads: int = 6,
        dk: int = 128,
        dv: int = 64,
        nh: int = 3,
        steps: int = 1,
        save_snaps: bool = False,
        norm_eps: float = 1e-5,
        qkvg_col_tiles: Optional[int] = None,
        db_col_tile0: int = 0,
    ):
        assert dk % 32 == 0 and dv % 32 == 0 and nh == 3
        self.device = device
        self.num_heads = num_heads
        self.dk_tiles = dk // 32
        self.dv_tiles = dv // 32
        self.s_tiles = self.dk_tiles * self.dv_tiles
        self.nh = nh
        self.steps = steps
        self.save_snaps = bool(save_snaps and steps > 1)
        self.inv_dv_bits = _f32_bits(1.0 / float(dv))
        self.norm_eps_bits = _f32_bits(norm_eps)
        self.gate_col_tile0 = num_heads * ((1 + nh) * self.dk_tiles + nh * self.dv_tiles)
        default_nt = self.gate_col_tile0 + num_heads * self.dv_tiles
        self.qkvg_col_tiles = qkvg_col_tiles if qkvg_col_tiles is not None else default_nt
        self.db_col_tile0 = int(db_col_tile0)
        self.cores = [ttnn.CoreCoord(h, 0) for h in range(num_heads)]
        self.core_range_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_heads - 1, 0))]
        )
        self._cache = _CachedProgram()

    def _build(self, q, k, v, db, db_params, qkvg, o_norm_w, state_S, out_bf16, snaps_S):
        cs = self.core_range_set
        dkt, dvt, st, nh, T = self.dk_tiles, self.dv_tiles, self.s_tiles, self.nh, self.steps
        save = 1 if self.save_snaps else 0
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
            _cb_f32(0, st), _cb_f32(1, 2 * dkt), _cb_f32(2, nh * dkt), _cb_f32(3, nh * dvt),
            _cb_f32(4, 2), _cb_f32(5, nh), _cb_f32(6, 1), _cb_f32(7, 2 * dvt), _cb_f32(8, dvt),
            _cb_f32(16, st), _cb_f32(17, st), _cb_f32(18, dvt), _cb_f32(19, dvt),
            _cb_f32(20, dkt), _cb_f32(21, st), _cb_f32(22, dvt), _cb_f32(23, st),
            _cb_bf16(24, 2 * dvt), _cb_f32(25, st), _cb_bf16(26, dvt),
            _cb_f32(29, dvt), _cb_f32(30, 1), _cb_f32(31, 1),
        ]

        r_ct = [
            dkt, dvt, nh, T, self.qkvg_col_tiles, self.gate_col_tile0, self.db_col_tile0,
            _is_dram(q), _is_dram(k), _is_dram(v), _is_dram(db), _is_dram(state_S),
            _is_dram(db_params), _is_dram(qkvg), _is_dram(o_norm_w),
        ]
        r_addrs = [
            q.buffer_address(), k.buffer_address(), v.buffer_address(),
            db.buffer_address(), state_S.buffer_address(), db_params.buffer_address(),
            qkvg.buffer_address(), o_norm_w.buffer_address(),
        ]
        reader = ttnn.KernelDescriptor(
            kernel_source=str(_FUSED_READER_KERNEL),
            core_ranges=cs,
            compile_time_args=r_ct,
            runtime_args=[(core, [h] + r_addrs) for h, core in enumerate(self.cores)],
            config=ttnn.ReaderConfigDescriptor(),
        )

        fp32_dest_cbs = {0, 3, 4, 5, 7, 8, 16, 17, 18, 21, 22, 29, 30, 31}
        comp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        comp_cfg.unpack_to_dest_mode = [
            ttnn.UnpackToDestMode.UnpackToDestFp32 if i in fp32_dest_cbs else ttnn.UnpackToDestMode.Default
            for i in range(64)
        ]
        compute = ttnn.KernelDescriptor(
            kernel_source=str(_FUSED_COMPUTE_KERNEL),
            core_ranges=cs,
            compile_time_args=[dkt, dvt, nh, T, save],
            runtime_args=[],
            defines=ttmx_v86_defines(),
            config=comp_cfg,
        )

        w_ct = [
            dkt, dvt, T, save,
            _is_dram(out_bf16), _is_dram(state_S), _is_dram(snaps_S),
        ]
        w_addrs = [
            out_bf16.buffer_address(), state_S.buffer_address(), snaps_S.buffer_address(),
            self.inv_dv_bits, self.norm_eps_bits,
        ]
        writer = ttnn.KernelDescriptor(
            kernel_source=str(_FUSED_WRITER_KERNEL),
            core_ranges=cs,
            compile_time_args=w_ct,
            runtime_args=[(core, [h, self.num_heads] + w_addrs) for h, core in enumerate(self.cores)],
            config=ttnn.WriterConfigDescriptor(),
        )
        return ttnn.ProgramDescriptor(kernels=[reader, compute, writer], cbs=cbs)

    def run(self, q, k, v, db, db_params, qkvg, o_norm_w, state_S, out_bf16, snaps_S=None):
        snap_arg = snaps_S if snaps_S is not None else state_S
        tensors = [q, k, v, db, db_params, qkvg, o_norm_w, state_S, out_bf16, snap_arg]
        self._cache.run(tensors, lambda: self._build(*tensors))
        return out_bf16


class NemoChonkGDPSuper:
    """S6-GDP: 1-launch fused Conv1d+SiLU+L2 + Decay+3xHouseholder+Readout+GatedRMSNorm -> RNE BF16.

    Eliminates 32 launches/token and ALL q_c/k_c/v_c L1/DRAM round-trips!
    """

    def __init__(
        self,
        device,
        *,
        num_heads: int = 6,
        d_k: int = 128,
        d_v: int = 64,
        num_householder: int = 3,
        steps: int = 1,
        qkvg_col_tiles: int = 146,
        gate_col_tile0: int = 132,
        db_col_tile0: int = 144,
        save_snaps: bool = False,
        l2_eps: float = 1e-6,
        norm_eps: float = 1e-5,
        batch_size: int = 1,
        max_slots: int = 1,
        first_row: int = 0,
    ):
        """With `batch_size` > 1, lane b computes one step for row `first_row` + b of the inputs, from and to the states
        that the same entry of `slot_ids` (and `slot_ids_out`) names."""
        assert d_k % 32 == 0 and d_v % 32 == 0 and steps >= 1
        assert batch_size >= 1 and batch_size <= 8
        if batch_size > 1:
            assert steps == 1 and not save_snaps and max_slots >= batch_size
        self.device = device
        self.num_heads = num_heads
        self.dk_tiles = d_k // 32
        assert d_v == 64, "12-core Dv-split NemoChonkGDPSuper requires d_v=64"
        self.dv_tiles = 1  # 2 cores per head (dv_half in {0, 1}) -> S_tiles = 4!
        self.s_tiles = self.dk_tiles * self.dv_tiles
        self.nh = num_householder
        self.steps = steps
        self.batch_size = int(batch_size)
        self.first_row = int(first_row)
        assert first_row == 0 or batch_size > 1 and first_row + batch_size <= 32
        self.max_slots = int(max_slots)
        self.qkvg_col_tiles = qkvg_col_tiles
        self.gate_col_tile0 = gate_col_tile0
        self.db_col_tile0 = db_col_tile0
        self.save_snaps = bool(save_snaps) and steps > 1
        self.q_scale_bits = _f32_bits(1.0 / (d_k ** 0.5))
        self.l2_eps_bits = _f32_bits(l2_eps)
        self.inv_dv_bits = _f32_bits(1.0 / float(d_v))
        self.norm_eps_bits = _f32_bits(norm_eps)
        if self.batch_size == 1:
            # 6x2 grid: (h, 0) and (h, 1) for each head h in 0..num_heads-1
            self.cores = [(ttnn.CoreCoord(h, c), 0, h, c) for c in (0, 1) for h in range(num_heads)]
            self.core_range_set = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_heads - 1, 1))]
            )
        else:
            # Linear pack B * num_heads * 2 cores onto device grid (max 96 <= 110 on Blackhole)
            grid = device.compute_with_storage_grid_size()
            total_cores = self.batch_size * num_heads * 2
            assert total_cores <= grid.x * grid.y, f"Need {total_cores} cores, grid has {grid.x}x{grid.y}"
            self.cores = []
            idx = 0
            for b in range(self.batch_size):
                for c in (0, 1):
                    for h in range(num_heads):
                        self.cores.append((ttnn.CoreCoord(idx % grid.x, idx // grid.x), b, h, c))
                        idx += 1
            # Build minimal CoreRangeSet from linear core prefix
            full_rows = total_cores // grid.x
            rem = total_cores % grid.x
            ranges = []
            if full_rows > 0:
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, full_rows - 1)))
            if rem > 0:
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
            self.core_range_set = ttnn.CoreRangeSet(ranges)
        coord_map = {(b, h, c): core for core, b, h, c in self.cores}
        self._peer_noc = {
            (b, h, c): device.worker_core_from_logical_core(coord_map[(b, h, 1 - c)])
            for _, b, h, c in self.cores
        }
        self._cache = _CachedProgram()

    def _build(self, qkvg, conv_w, conv_st, state_S, db_params, o_norm_w, out_bf16, snaps_S, snaps_C, slot_ids, slot_ids_out):
        cs = self.core_range_set
        dkt, dvt, st, nh, T = self.dk_tiles, self.dv_tiles, self.s_tiles, self.nh, self.steps
        save = 1 if self.save_snaps else 0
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
            _cb_f32(0, st), _cb_f32(1, 4), _cb_f32(2, 3), _cb_f32(3, 1),
            _cb_f32(4, 2), _cb_f32(5, nh), _cb_f32(6, 1), _cb_f32(7, dvt), _cb_f32(8, dvt),
            _cb_f32(9, dkt), _cb_f32(10, nh * dkt), _cb_f32(11, nh * dvt),
            _cb_f32(12, 1), _cb_f32(13, 1), _cb_f32(14, 1), _cb_f32(15, 1),
            _cb_f32(16, st), _cb_f32(17, st), _cb_f32(18, dvt), _cb_f32(19, dvt),
            _cb_f32(20, dkt), _cb_f32(21, st), _cb_f32(22, dvt), _cb_f32(23, st),
            _cb_bf16(24, dvt), _cb_f32(25, st), _cb_bf16(26, dvt),
            _cb_f32(27, 1), _cb_f32(28, 3), _cb_f32(29, dvt), _cb_f32(30, 1), _cb_f32(31, 1),
        ]

        bmode = 1 if self.batch_size > 1 else 0
        r_ct = [
            self.num_heads, dkt, dvt, nh, T,
            self.qkvg_col_tiles, self.gate_col_tile0, self.db_col_tile0,
            _is_dram(qkvg), _is_dram(conv_w), _is_dram(conv_st),
            _is_dram(state_S), _is_dram(db_params), _is_dram(o_norm_w),
            bmode, self.max_slots, _is_dram(slot_ids),
        ]
        r_addrs = [
            qkvg.buffer_address(), conv_w.buffer_address(), conv_st.buffer_address(),
            state_S.buffer_address(), db_params.buffer_address(), o_norm_w.buffer_address(),
        ]
        slot_addr = slot_ids.buffer_address()
        reader = ttnn.KernelDescriptor(
            kernel_source=str(_SUPER_READER_KERNEL),
            core_ranges=cs,
            compile_time_args=r_ct,
            runtime_args=[
                (core, [h] + r_addrs + [c] + ([self.first_row + b, slot_addr] if bmode else []))
                for core, b, h, c in self.cores
            ],
            config=ttnn.ReaderConfigDescriptor(),
        )

        # UnpackToDestFp32 on all SFPU FP32 CBs; Default on matmul/transpose inputs (9=q, 10=k, 19=delta, 20=kt, 23=S_mm, 24=out)
        fp32_dest_cbs = {0, 1, 2, 3, 4, 5, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 27, 28, 29, 30, 31}
        comp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        comp_cfg.unpack_to_dest_mode = [
            ttnn.UnpackToDestMode.UnpackToDestFp32 if i in fp32_dest_cbs else ttnn.UnpackToDestMode.Default
            for i in range(64)
        ]
        compute = ttnn.KernelDescriptor(
            kernel_source=str(_SUPER_COMPUTE_KERNEL),
            core_ranges=cs,
            compile_time_args=[dkt, dvt, nh, T, save],
            runtime_args=[],
            defines=ttmx_v86_defines(),
            config=comp_cfg,
        )

        w_ct = [
            dkt, dvt, nh, T, save,
            _is_dram(out_bf16), _is_dram(state_S), _is_dram(snaps_S),
            _is_dram(conv_st), _is_dram(snaps_C),
            bmode, self.max_slots, _is_dram(slot_ids_out),
        ]
        w_addrs = [
            out_bf16.buffer_address(), state_S.buffer_address(), snaps_S.buffer_address(),
            conv_st.buffer_address(), snaps_C.buffer_address(),
            self.q_scale_bits, self.l2_eps_bits, self.inv_dv_bits, self.norm_eps_bits,
        ]
        writer = ttnn.KernelDescriptor(
            kernel_source=str(_SUPER_WRITER_KERNEL),
            core_ranges=cs,
            compile_time_args=w_ct,
            runtime_args=[
                (
                    core,
                    [h, self.num_heads] + w_addrs
                    + [c, int(self._peer_noc[(b, h, c)].x), int(self._peer_noc[(b, h, c)].y)]
                    + ([self.first_row + b, slot_ids_out.buffer_address()] if bmode else []),
                )
                for core, b, h, c in self.cores
            ],
            config=ttnn.WriterConfigDescriptor(),
        )
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=cs, initial_value=0),
        ]
        return ttnn.ProgramDescriptor(kernels=[reader, compute, writer], cbs=cbs, semaphores=sems)

    def run(self, qkvg, conv_w, conv_st, state_S, db_params, o_norm_w, out_bf16, snaps_S=None, snaps_C=None, slot_ids=None,
            slot_ids_out=None):
        """Lanes whose entry in `slot_ids_out` (default: `slot_ids`) is no slot compute, but store no state."""
        ss = snaps_S if snaps_S is not None else state_S
        sc = snaps_C if snaps_C is not None else conv_st
        sids = slot_ids if slot_ids is not None else state_S
        if self.batch_size > 1 and slot_ids is None:
            raise ValueError("NemoChonkGDPSuper(batch_size>1) requires explicit slot_ids tensor")
        tensors = [qkvg, conv_w, conv_st, state_S, db_params, o_norm_w, out_bf16, ss, sc, sids,
                   slot_ids_out if slot_ids_out is not None else sids]
        self._cache.run(tensors, lambda: self._build(*tensors))
        return out_bf16
