"""D3-MoE & D4 Fused Ops:
  - NemoChonkClampedRelu2: 1-launch hardware-SFPU FP32 relu(clamp*tanh(x/clamp))^2 -> RNE BF16
  - NemoChonkShardArgmax: 16-core BRISC-only exact FP32 shard argmax (65,536 logits -> 64 B [idx, val])
  - NemoChonkShardMinPFilter: argmax plus every token close enough to it to survive min_p
  - NemoChonkLogitRow: one row of a tiled logit shard, row-major, for the host
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import List, NamedTuple, Sequence

import ttnn
from ttmx.blocks.ops import ttmx_v86_defines

from ttmx.kernels.k1_moe import _CachedProgram

_KERNELS_DIR = Path(__file__).resolve().parent / "src"
_CR2_READER = _KERNELS_DIR / "nemochonk_clamped_relu2_reader.cpp"
_CR2_COMPUTE = _KERNELS_DIR / "nemochonk_clamped_relu2_compute.cpp"
_CR2_WRITER = _KERNELS_DIR / "nemochonk_clamped_relu2_writer.cpp"
_ARGMAX_KERNEL = _KERNELS_DIR / "nemochonk_shard_argmax.cpp"
_MINP_KERNEL = _KERNELS_DIR / "nemochonk_shard_minp.cpp"
_LOGIT_ROW_KERNEL = _KERNELS_DIR / "nemochonk_logit_row.cpp"

_FP32_TILE_BYTES = 4096
_BF16_TILE_BYTES = 2048


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _is_dram(t: ttnn.Tensor) -> int:
    return 1 if t.memory_config().buffer_type == ttnn.BufferType.DRAM else 0


class NemoChonkClampedRelu2:
    """Fused 1-launch FP32 clamped squared-ReLU -> RNE BF16 (or FP32) for [1, 1, M<=32, dim] tensors."""

    def __init__(self, device, *, dim: int = 1024, clamp_scale: float = 16.0, grid_x: int = 8, grid_y: int = 4, out_fp32: bool = False):
        assert dim % 32 == 0
        total_tiles = dim // 32
        num_cores = grid_x * grid_y
        assert total_tiles % num_cores == 0, f"dim/32={total_tiles} must divide by {num_cores}"
        self.device = device
        self.dim = dim
        self.out_fp32 = bool(out_fp32)
        self.tiles_per_core = total_tiles // num_cores
        self.inv_clamp_bits = _f32_bits(1.0 / float(clamp_scale))
        self.clamp_bits = _f32_bits(float(clamp_scale))
        self.cores = [ttnn.CoreCoord(x, y) for y in range(grid_y) for x in range(grid_x)]
        self.core_range_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))]
        )
        self._cache = _CachedProgram()

    def _build(self, x_in, out_t, out_tile_offset: int = 0):
        cs = self.core_range_set
        nt = self.tiles_per_core
        tile32 = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
        out_dt = ttnn.float32 if self.out_fp32 else ttnn.bfloat16
        out_tb = _FP32_TILE_BYTES if self.out_fp32 else _BF16_TILE_BYTES
        cbs = [
            ttnn.CBDescriptor(
                total_size=nt * _FP32_TILE_BYTES, core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.float32, _FP32_TILE_BYTES, tile32)],
            ),
            ttnn.CBDescriptor(
                total_size=2 * _FP32_TILE_BYTES, core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.float32, _FP32_TILE_BYTES, tile32)],
            ),
            ttnn.CBDescriptor(
                total_size=nt * out_tb, core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(16, out_dt, out_tb, tile32)],
            ),
        ]
        reader = ttnn.KernelDescriptor(
            kernel_source=str(_CR2_READER),
            core_ranges=cs,
            compile_time_args=[nt, _is_dram(x_in)],
            runtime_args=[(c, [cid, x_in.buffer_address(), self.inv_clamp_bits, self.clamp_bits]) for cid, c in enumerate(self.cores)],
            config=ttnn.ReaderConfigDescriptor(),
        )
        comp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        comp_cfg.unpack_to_dest_mode = [
            ttnn.UnpackToDestMode.UnpackToDestFp32 if i in (0, 1) else ttnn.UnpackToDestMode.Default
            for i in range(64)
        ]
        compute = ttnn.KernelDescriptor(
            kernel_source=str(_CR2_COMPUTE),
            core_ranges=cs,
            compile_time_args=[nt, 1 if self.out_fp32 else 0],
            runtime_args=[],
            defines=ttmx_v86_defines(),
            config=comp_cfg,
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(_CR2_WRITER),
            core_ranges=cs,
            compile_time_args=[nt, _is_dram(out_t), 1 if self.out_fp32 else 0],
            runtime_args=[(c, [cid, out_t.buffer_address(), int(out_tile_offset)]) for cid, c in enumerate(self.cores)],
            config=ttnn.WriterConfigDescriptor(),
        )
        return ttnn.ProgramDescriptor(kernels=[reader, compute, writer], cbs=cbs)

    def run(self, x_in: ttnn.Tensor, out_t: ttnn.Tensor, out_tile_offset: int = 0) -> ttnn.Tensor:
        tensors = [x_in, out_t]
        sig = (tuple((int(t.buffer_address()), tuple(t.padded_shape), str(t.memory_config())) for t in tensors), int(out_tile_offset))
        if self._cache.program is None or sig != self._cache.signature:
            self._cache.program = self._build(x_in, out_t, out_tile_offset=out_tile_offset)
            self._cache.signature = sig
        ttnn.generic_op(tensors, self._cache.program)
        return out_t


class NemoChonkShardArgmax:
    """D4: 16-core exact FP32 shard argmax for [1, 1, M<=8, vocab_shard] -> [1, 1, 1, 16] uint32 L1."""

    def __init__(self, device, *, vocab_shard: int = 65536, rows: int = 1, grid_x: int = 8, grid_y: int = 2):
        assert vocab_shard % 32 == 0 and 1 <= rows <= 8
        total_tiles = vocab_shard // 32
        num_cores = grid_x * grid_y
        assert total_tiles % num_cores == 0
        self.device = device
        self.vocab_shard = vocab_shard
        self.rows = rows
        self.num_cores = num_cores
        self.tiles_per_core = total_tiles // num_cores
        self.cores = [ttnn.CoreCoord(x, y) for y in range(grid_y) for x in range(grid_x)]
        self.core_range_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))]
        )
        c0_noc = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        self.red_x, self.red_y = int(c0_noc.x), int(c0_noc.y)
        self._cache = _CachedProgram()

    def _build(self, lg_sh, out_u32):
        cs = self.core_range_set
        tile32 = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
        cbs = [
            ttnn.CBDescriptor(
                total_size=2 * _FP32_TILE_BYTES, core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.float32, _FP32_TILE_BYTES, tile32)],
            ),
            ttnn.CBDescriptor(
                total_size=_FP32_TILE_BYTES, core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.float32, _FP32_TILE_BYTES, tile32)],
            ),
            ttnn.CBDescriptor(
                total_size=_FP32_TILE_BYTES, core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.float32, _FP32_TILE_BYTES, tile32)],
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cs, initial_value=0)]
        k = ttnn.KernelDescriptor(
            kernel_source=str(_ARGMAX_KERNEL),
            core_ranges=cs,
            compile_time_args=[self.tiles_per_core, self.rows, self.num_cores, _is_dram(lg_sh), _is_dram(out_u32)],
            runtime_args=[
                (c, [cid, self.red_x, self.red_y, lg_sh.buffer_address(), out_u32.buffer_address()])
                for cid, c in enumerate(self.cores)
            ],
            config=ttnn.WriterConfigDescriptor(),
        )
        return ttnn.ProgramDescriptor(kernels=[k], cbs=cbs, semaphores=sems)

    def run(self, lg_sh: ttnn.Tensor, out_u32: ttnn.Tensor) -> ttnn.Tensor:
        tensors = [lg_sh, out_u32]
        self._cache.run(tensors, lambda: self._build(*tensors))
        return out_u32


VOCAB_SHARD = 65536  # logits per chip


class MinPRow(NamedTuple):
    """One row's argmax and every token within the filter's margin of it. With `overflow` the tokens are incomplete."""

    top1: int
    ids: List[int]
    values: List[float]
    overflow: bool


def _bits_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]


class NemoChonkShardMinPFilter:
    """D4b: multi-core exact FP32 shard argmax + min_p candidate filter for [1, 1, M<=16, vocab_shard].
    Writes [1, 1, M, 256] uint32 ROW_MAJOR L1 (1024 B/row):
      row[0]=max_idx, row[1]=max_bits, row[2]=count (<=126), row[3]=overflow,
      row[4+2*j]=cand_idx, row[4+2*j+1]=cand_bits.
    """

    def __init__(
        self,
        device,
        *,
        vocab_shard: int = 65536,
        rows: int = 1,
        margin: float = 5.5,
        grid_x: int = 8,
        grid_y: int = 2,
    ):
        assert vocab_shard % 32 == 0 and 1 <= rows <= 16
        total_tiles = vocab_shard // 32
        num_cores = grid_x * grid_y
        assert total_tiles % num_cores == 0
        self.device = device
        self.vocab_shard = vocab_shard
        self.rows = rows
        self.margin = float(margin)
        self.margin_bits = _f32_bits(self.margin)
        self.num_cores = num_cores
        self.tiles_per_core = total_tiles // num_cores
        self.cores = [ttnn.CoreCoord(x, y) for y in range(grid_y) for x in range(grid_x)]
        self.core_range_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))]
        )
        noc_coords = [device.worker_core_from_logical_core(c) for c in self.cores]
        self.red_x, self.red_y = int(noc_coords[0].x), int(noc_coords[0].y)
        self.worker_noc_flat = []
        for nc in noc_coords:
            self.worker_noc_flat.extend([int(nc.x), int(nc.y)])
        self._cache = _CachedProgram()

    def _build(self, lg_sh, out_u32):
        cs = self.core_range_set
        tile32 = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
        row_bytes = 1024
        # CB 1 on core 0: one slot of (index, bits) pairs per core, then the thresholds and the shard maxima.
        slot_bytes = 64 if self.rows <= 8 else 128
        thresh_offset = max(2048, self.num_cores * slot_bytes)
        cbs = [
            ttnn.CBDescriptor(
                total_size=2 * _FP32_TILE_BYTES, core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.float32, _FP32_TILE_BYTES, tile32)],
            ),
            ttnn.CBDescriptor(
                total_size=thresh_offset + 2048, core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.uint32, thresh_offset + 2048)],
            ),
            ttnn.CBDescriptor(
                total_size=self.rows * row_bytes, core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.uint32, self.rows * row_bytes)],
            ),
            ttnn.CBDescriptor(
                total_size=self.num_cores * self.rows * row_bytes, core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.uint32, self.num_cores * self.rows * row_bytes)],
            ),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=cs, initial_value=0),
        ]
        k = ttnn.KernelDescriptor(
            kernel_source=str(_MINP_KERNEL),
            core_ranges=cs,
            compile_time_args=[
                self.tiles_per_core, self.rows, self.num_cores,
                _is_dram(lg_sh), _is_dram(out_u32), self.margin_bits,
                slot_bytes, thresh_offset,
            ],
            runtime_args=[
                (
                    c,
                    [cid, self.red_x, self.red_y, lg_sh.buffer_address(), out_u32.buffer_address()]
                    + (self.worker_noc_flat if cid == 0 else []),
                )
                for cid, c in enumerate(self.cores)
            ],
            config=ttnn.WriterConfigDescriptor(),
        )
        return ttnn.ProgramDescriptor(kernels=[k], cbs=cbs, semaphores=sems)

    def run(self, lg_sh: ttnn.Tensor, out_u32: ttnn.Tensor) -> ttnn.Tensor:
        tensors = [lg_sh, out_u32]
        self._cache.run(tensors, lambda: self._build(*tensors))
        return out_u32


def decode_minp_rows(raw: Sequence[Sequence[Sequence[int]]], rows: int, margin: float) -> List[MinPRow]:
    """Merge the per-chip outputs of `NemoChonkShardMinPFilter` ([chip][row][256] integers) into one result per row."""
    out = []
    for r in range(rows):
        chips = [chip[r] for chip in raw]
        maxima = [_bits_f32(row[1]) for row in chips]
        best = max(range(len(chips)), key=lambda c: maxima[c])  # the lowest chip wins a tie
        ids: List[int] = []
        values: List[float] = []
        overflow = False
        for c, row in enumerate(chips):
            if maxima[c] < maxima[best] - margin:
                continue  # nothing on this chip can survive
            overflow |= int(row[3]) != 0
            for j in range(int(row[2])):
                ids.append(c * VOCAB_SHARD + int(row[4 + 2 * j]))
                values.append(_bits_f32(row[5 + 2 * j]))
        out.append(MinPRow(best * VOCAB_SHARD + int(chips[best][0]), ids, values, overflow))
    return out


class NemoChonkLogitRow:
    """Copy one row of a TILE logit shard into a small row-major buffer for the host (see nemochonk_logit_row.cpp)."""

    CORES = 8

    def __init__(self, vocab_shard: int = VOCAB_SHARD) -> None:
        self.tiles_per_core, rest = divmod(vocab_shard // 32, self.CORES)
        assert vocab_shard % 32 == 0 and rest == 0
        self.shape = (1, 1, self.CORES, vocab_shard // self.CORES)  # one page per core
        self.core_range_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.CORES - 1, 0))]
        )

    def run(self, logits: ttnn.Tensor, row: int, out: ttnn.Tensor) -> ttnn.Tensor:
        if not 0 <= row < min(32, int(logits.shape[-2])):
            raise ValueError(f"row {row} is outside logits of shape {tuple(logits.shape)}")
        page = self.tiles_per_core * 128
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(_LOGIT_ROW_KERNEL),
            core_ranges=self.core_range_set,
            compile_time_args=[self.tiles_per_core, _is_dram(logits), _is_dram(out)],
            runtime_args=[
                (ttnn.CoreCoord(c, 0), [c, row, logits.buffer_address(), out.buffer_address()])
                for c in range(self.CORES)
            ],
            config=ttnn.WriterConfigDescriptor(),
        )
        cb = ttnn.CBDescriptor(
            total_size=page, core_ranges=self.core_range_set,
            format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, page)],
        )
        ttnn.generic_op([logits, out], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[]))
        return out
