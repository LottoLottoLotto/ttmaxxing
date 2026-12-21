"""K1 custom MoE kernels for NemoChonk-Nano-95B on Blackhole (single-chip and 1x4 TP=4 mesh).

Components:
  - shuffle_for_banks: pack [E, K, N] weights into column-major per-bank [E*K, N] BFP8_B WIDTH_SHARDED DRAM tensor
  - NemoChonkTopKRouting: FP32 score-space sigmoid + bias top-k routing on device (1/2/4/8/16 rows)
  - NemoChonkBatchedExperts: streamed bank-shuffled w1 (+ fused clamped_relu2 * weight) -> w2 (+ FP32 DEST sum)
  - K1Buffers: pre-allocated L1 scratch/output buffers so forward allocates ZERO device memory (trace-safe)
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Optional, Tuple

import torch
import ttnn
from nemochonk_tt.ops import ttmx_v86_defines

from nemochonk_tt.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedKernelDescriptor,
)

_KERNELS = Path(__file__).resolve().parent / "kernels"
_ROUTING_KERNEL = _KERNELS / "nemochonk_routing.cpp"
_ROUTING_FUSED_READER = _KERNELS / "nemochonk_routing_fused_reader.cpp"
_ROUTING_FUSED_COMPUTE = _KERNELS / "nemochonk_routing_fused_compute.cpp"
_ROUTING_FUSED_WRITER = _KERNELS / "nemochonk_routing_fused_writer.cpp"
_EXPERTS_KERNEL = _KERNELS / "nemochonk_experts_kernel.cpp"
_NOC_MAX_BURST = 16384  # Blackhole max NOC burst
_DOWN_ACCUMULATORS = 4  # FP32 DEST slots in half-sync


def _row_ranges(cores) -> ttnn.CoreRangeSet:
    """Pack cores into row-contiguous rectangular CoreRanges."""
    ranges = []
    for core in sorted(cores, key=lambda c: (c.y, c.x)):
        if ranges and ranges[-1][1] == core.y and ranges[-1][2] + 1 == core.x:
            ranges[-1][2] = core.x
        else:
            ranges.append([core.x, core.y, core.x])
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y), ttnn.CoreCoord(x1, y)) for x0, y, x1 in ranges]
    )


def _accessor_args(tensor: ttnn.Tensor) -> list[int]:
    accessor = ttnn.TensorAccessorArgs(tensor)
    if accessor.get_common_runtime_args():
        raise ValueError("K1 accessors require compile-time metadata only")
    return list(accessor.get_compile_time_args())


def _bank_cores(device) -> list:
    return device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)


def _bank_args(cores) -> tuple[list, list]:
    bank_ids, vcs = [], []
    for idx, core in enumerate(cores):
        vc = idx & 0x3
        for j in range(idx):
            if cores[j].y == core.y and (j & 0x3) == (idx & 0x3):
                vc = (vc + 1) & 0x3
                break
        bank_ids.append((core, idx))
        vcs.append((core, vc))
    return bank_ids, vcs


def _bank_workers(device, bank_cores, splits: int):
    grid = device.compute_with_storage_grid_size()
    taken = {(c.x, c.y) for c in bank_cores}
    workers = []
    for core in bank_cores:
        chosen = [core]
        for x in [*range(core.x + 1, grid.x), *range(core.x - 1, -1, -1)]:
            if len(chosen) == splits:
                break
            if (x, core.y) not in taken:
                taken.add((x, core.y))
                chosen.append(ttnn.CoreCoord(x, core.y))
        if len(chosen) != splits:
            raise ValueError(f"cannot place {splits} workers beside bank core {core}")
        workers.append(chosen)
    return workers


def _read_page(block_bytes: int, tile_bytes: int) -> int:
    page = (_NOC_MAX_BURST // tile_bytes) * tile_bytes
    while page > tile_bytes and (block_bytes % page) != 0:
        page -= tile_bytes
    if block_bytes % page != 0:
        raise ValueError(f"block_bytes={block_bytes} not divisible by tile_bytes={tile_bytes}")
    return page


def _cb(core_set, index: int, fmt, page_size: int, tiles: int, tile) -> ttnn.CBDescriptor:
    return ttnn.CBDescriptor(
        total_size=page_size * tiles,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(index, fmt, page_size, tile)],
    )


def _scratch_cb(core_set, index: int, size: int) -> ttnn.CBDescriptor:
    return ttnn.CBDescriptor(
        total_size=size,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(index, ttnn.bfloat16, size)],
    )


def shuffle_for_banks(weights: torch.Tensor, banks: int = 8) -> torch.Tensor:
    """Pack [E, K, N] -> [E*K, N] whose WIDTH_SHARDED bank shards store each expert's
    [K, N/banks] block in column-major tile order (K tiles contiguous per output column)."""
    e, k, n = weights.shape
    assert k % 32 == 0 and n % (32 * banks) == 0, f"Bad shape {(e, k, n)} for banks={banks}"
    kt, per_n_t = k // 32, n // banks // 32
    tiles = weights.reshape(e, kt, 32, banks, per_n_t, 32).permute(3, 0, 4, 1, 2, 5)
    tiles = tiles.reshape(banks, e * kt, per_n_t, 32, 32).permute(1, 3, 0, 2, 4)
    return tiles.reshape(e * k, n).contiguous()


def make_dram_bank_sharded_config(device, rows_total: int, cols_total: int) -> ttnn.MemoryConfig:
    banks = device.dram_grid_size().x
    assert cols_total % banks == 0
    dram_grid = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))}
    )
    shard_spec = ttnn.ShardSpec(
        dram_grid, (rows_total, cols_total // banks), ttnn.ShardOrientation.ROW_MAJOR
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, shard_spec)


def to_bank_sharded_bfp8(
    device,
    weights_ekn: Optional[torch.Tensor],
    *,
    num_experts: int,
    k_dim: int,
    n_local: int,
    mesh_mapper=None,
    cache_file_name: Optional[str] = None,
    loader_fn=None,
) -> ttnn.Tensor:
    """Upload bank-shuffled [E, K, N_local] (or TP-sharded 2D via mesh_mapper) as DRAM WIDTH_SHARDED BFP8_B."""
    banks = device.dram_grid_size().x
    mem_cfg = make_dram_bank_sharded_config(device, num_experts * k_dim, n_local)

    if cache_file_name is not None:
        p = Path(cache_file_name)
        p.parent.mkdir(parents=True, exist_ok=True)
        existing = list(p.parent.glob(f"{p.name}*.tensorbin"))
        if existing:
            return ttnn.as_tensor(
                None,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=mem_cfg,
                mesh_mapper=mesh_mapper,
                cache_file_name=cache_file_name,
            )

    if weights_ekn is None:
        assert loader_fn is not None
        weights_ekn = loader_fn()

    if weights_ekn.ndim == 3:
        shuffled = shuffle_for_banks(weights_ekn, banks=banks)
    else:
        shuffled = weights_ekn

    if cache_file_name is not None:
        return ttnn.as_tensor(
            shuffled,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mem_cfg,
            mesh_mapper=mesh_mapper,
            cache_file_name=cache_file_name,
        )

    return ttnn.from_torch(
        shuffled,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mem_cfg,
        mesh_mapper=mesh_mapper,
    )


class _CachedProgram:
    """Rebuild a ProgramDescriptor only when its tensor buffer addresses or shapes change."""

    def __init__(self) -> None:
        self.program = None
        self.signature = None

    def run(self, tensors: list[ttnn.Tensor], build) -> None:
        sig = tuple((int(t.buffer_address()), tuple(t.padded_shape), str(t.memory_config())) for t in tensors)
        if self.program is None or sig != self.signature:
            self.program = build()
            self.signature = sig
        ttnn.generic_op(tensors, self.program)


class NemoChonkTopKRouting:
    """On-device FP32 score-space sigmoid+bias top-k routing (1/2/4/8/16 rows).

    Expects pre-computed L1 FP32 tile tensors:
      keys   [1, 1, rows, E] = sigmoid(logits) + router_biases
      scores [1, 1, rows, E] = sigmoid(logits)
    Writes into pre-allocated L1 ROW_MAJOR tensors (zero device allocation):
      selection [1, 1, 1, width]    UINT16 (ascending union IDs; selection[width-1] = count)
      weights   [1, 1, rows, width] BF16   (per-row normalized scores * routed_scale)
    """

    def __init__(
        self,
        device,
        num_experts: int,
        top_k: int,
        rows: int = 1,
        routed_scale: float = 3.16,
    ) -> None:
        if rows not in (1, 2, 4, 8, 16):
            raise ValueError(f"rows must be in (1,2,4,8,16), got {rows}")
        if not (num_experts % 32 == 0 or num_experts == 16):
            raise ValueError(f"num_experts must be 16 or multiple of 32, got {num_experts}")
        self.device = device
        self.num_experts = num_experts
        self.top_k = top_k
        self.rows = rows
        self.routed_scale = routed_scale
        self.routed_scale_bits = struct.unpack("<I", struct.pack("<f", float(routed_scale)))[0]
        self.width = ((rows * top_k + 1 + 31) // 32) * 32
        grid = device.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(rows)]
        self._merge_core = device.worker_core_from_logical_core(self.cores[0])
        self._cache = _CachedProgram()

    def alloc_outputs(self) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
        selection = ttnn.empty(
            [1, 1, 1, self.width],
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        weights = ttnn.empty(
            [1, 1, self.rows, self.width],
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        return selection, weights

    def _build(self, keys, scores, selection, weights):
        cs = _row_ranges(self.cores)
        ct_args = [
            self.num_experts,
            self.top_k,
            self.rows,
            self.width,
            self.routed_scale_bits,
        ]
        for t in (keys, scores, selection, weights):
            ct_args.extend(_accessor_args(t))

        addrs = [keys.buffer_address(), scores.buffer_address(), selection.buffer_address(), weights.buffer_address()]
        merge = [self._merge_core.x, self._merge_core.y]
        tiles = (self.num_experts + 31) // 32
        row_fp32_bytes = tiles * 128
        scratch = (
            2 * row_fp32_bytes
            + 128
            + self.rows * 128
            + (self.rows + 1) * self.width * 2
            + ((self.num_experts + 31) // 32) * 32
        )
        scratch_tiles = (scratch + 2047) // 2048
        tile = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
        cb0 = ttnn.CBDescriptor(
            total_size=scratch_tiles * 2048,
            core_ranges=cs,
            format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.bfloat16, 2048, tile)],
        )
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(_ROUTING_KERNEL),
            core_ranges=cs,
            compile_time_args=ct_args,
            runtime_args=[(core, addrs + [row] + merge) for row, core in enumerate(self.cores)],
            config=ttnn.ReaderConfigDescriptor(),
        )
        return ttnn.ProgramDescriptor(
            kernels=[kernel],
            cbs=[cb0],
            semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=cs, initial_value=0)],
        )

    def run(
        self,
        keys: ttnn.Tensor,
        scores: ttnn.Tensor,
        selection: ttnn.Tensor,
        weights: ttnn.Tensor,
    ) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
        if int(selection.shape[-1]) != self.width or int(weights.shape[-1]) != self.width:
            raise ValueError(
                f"NemoChonkTopKRouting(rows={self.rows}): selection/weights width mismatch "
                f"({int(selection.shape[-1])}, {int(weights.shape[-1])}) != {self.width}"
            )
        tensors = [keys, scores, selection, weights]
        self._cache.run(tensors, lambda: self._build(*tensors))
        return selection, weights


class NemoChonkFusedRouter:
    """S6-MoE: 1-launch fused sigmoid + bias + exact FP32 top-k routing + latent FP32->BF16 extraction.

    Inputs:
      gd     [1, 1, rows, 1280] FP32 TILE L1 (tiles 0..15 = gate logits, tiles 16..39 = latent FP32)
      bias32 [1, 1, 32, 512]    FP32 TILE DRAM (router_biases broadcast across 32 rows)
    Outputs (pre-allocated L1):
      selection [1, 1, 1, width]    UINT16 ROW_MAJOR
      weights   [1, 1, rows, width] BF16   ROW_MAJOR
      lat_bf16  [1, 1, rows, 768]   BF16   TILE L1
    """

    def __init__(
        self,
        device,
        num_experts: int = 512,
        latent: int = 768,
        top_k: int = 10,
        rows: int = 1,
        routed_scale: float = 3.16,
        num_cores: int = 8,
    ) -> None:
        assert rows in (1, 2, 4, 8, 16)
        assert num_experts % (32 * num_cores) == 0 and latent % (32 * num_cores) == 0
        self.device = device
        self.num_experts = num_experts
        self.latent = latent
        self.top_k = top_k
        self.rows = rows
        self.num_cores = num_cores
        self.gate_tiles_per_core = (num_experts // 32) // num_cores
        self.lat_tiles_per_core = (latent // 32) // num_cores
        self.lat_tile_offset = num_experts // 32
        self.routed_scale_bits = struct.unpack("<I", struct.pack("<f", float(routed_scale)))[0]
        self.width = ((rows * top_k + 1 + 31) // 32) * 32
        grid = device.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(num_cores)]
        self._merge_core = device.worker_core_from_logical_core(self.cores[0])
        self._cache = _CachedProgram()

    def _build(self, gd, bias32, selection, weights, lat_bf16):
        cs = _row_ranges(self.cores)
        tile32 = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
        fp32_tb, bf16_tb = 4096, 2048
        gt = self.gate_tiles_per_core
        lt = self.lat_tiles_per_core
        gd_dram = 1 if gd.memory_config().buffer_type == ttnn.BufferType.DRAM else 0
        bias_dram = 1 if bias32.memory_config().buffer_type == ttnn.BufferType.DRAM else 0
        lat_dram = 1 if lat_bf16.memory_config().buffer_type == ttnn.BufferType.DRAM else 0

        row_fp32_bytes = (self.num_experts // 32) * 128
        scratch_bytes = (
            2 * row_fp32_bytes
            + 128
            + self.rows * 128
            + (self.rows + 1) * self.width * 2
            + ((self.num_experts + 31) // 32) * 32
            + 256
        )
        scratch_tiles = (scratch_bytes + fp32_tb - 1) // fp32_tb

        cbs = [
            _cb(cs, 0, ttnn.float32, fp32_tb, gt, tile32),
            _cb(cs, 1, ttnn.float32, fp32_tb, gt, tile32),
            _cb(cs, 2, ttnn.float32, fp32_tb, lt, tile32),
            _cb(cs, 16, ttnn.float32, fp32_tb, gt, tile32),
            _cb(cs, 17, ttnn.float32, fp32_tb, gt, tile32),
            _cb(cs, 18, ttnn.bfloat16, bf16_tb, lt, tile32),
            _cb(cs, 19, ttnn.float32, fp32_tb, scratch_tiles, tile32),
        ]

        reader = ttnn.KernelDescriptor(
            kernel_source=str(_ROUTING_FUSED_READER),
            core_ranges=cs,
            compile_time_args=[gt, lt, self.lat_tile_offset, gd_dram, bias_dram],
            runtime_args=[
                (core, [cid, gd.buffer_address(), bias32.buffer_address()])
                for cid, core in enumerate(self.cores)
            ],
            config=ttnn.ReaderConfigDescriptor(),
        )
        comp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        comp_cfg.unpack_to_dest_mode = [
            ttnn.UnpackToDestMode.UnpackToDestFp32 if i in (0, 1, 2, 16, 17) else ttnn.UnpackToDestMode.Default
            for i in range(64)
        ]
        compute = ttnn.KernelDescriptor(
            kernel_source=str(_ROUTING_FUSED_COMPUTE),
            core_ranges=cs,
            compile_time_args=[gt, lt],
            defines=ttmx_v86_defines(),
            runtime_args=[],
            config=comp_cfg,
        )
        w_ct = [
            self.num_experts,
            self.top_k,
            self.rows,
            self.width,
            self.routed_scale_bits,
            self.num_cores,
            gt,
            lt,
            lat_dram,
        ]
        w_ct.extend(_accessor_args(selection))
        w_ct.extend(_accessor_args(weights))
        row_xy = []
        for r in range(self.rows):
            rc = self.device.worker_core_from_logical_core(self.cores[r])
            row_xy.extend([int(rc.x), int(rc.y)])
        w_common = [
            self._merge_core.x,
            self._merge_core.y,
            selection.buffer_address(),
            weights.buffer_address(),
            lat_bf16.buffer_address(),
            *row_xy,
        ]
        writer = ttnn.KernelDescriptor(
            kernel_source=str(_ROUTING_FUSED_WRITER),
            core_ranges=cs,
            compile_time_args=w_ct,
            runtime_args=[(core, [cid] + w_common) for cid, core in enumerate(self.cores)],
            config=ttnn.WriterConfigDescriptor(),
        )
        return ttnn.ProgramDescriptor(
            kernels=[reader, compute, writer],
            cbs=cbs,
            semaphores=[
                ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cs, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=cs, initial_value=0),
            ],
        )

    def run(self, gd, bias32, selection, weights, lat_bf16):
        if int(selection.shape[-1]) != self.width or int(weights.shape[-1]) != self.width:
            raise ValueError(
                f"NemoChonkFusedRouter(rows={self.rows}): selection/weights width mismatch "
                f"({int(selection.shape[-1])}, {int(weights.shape[-1])}) != {self.width}"
            )
        tensors = [gd, bias32, selection, weights, lat_bf16]
        self._cache.run(tensors, lambda: self._build(*tensors))
        return selection, weights, lat_bf16


class NemoChonkBatchedExperts:
    """Streamed bank-shuffled w1 (+ fused clamped_relu2 * weight) -> w2 (+ FP32 DEST sum).

    Supports rows in (1, 2, 4, 8, 16) and BFP8_B WIDTH_SHARDED DRAM weights.
    Zero device allocations inside run() when pre-allocated buffers are supplied.
    """

    def __init__(
        self,
        device,
        w1_bank: ttnn.Tensor,
        w2_bank: ttnn.Tensor,
        *,
        latent: int,
        intermediate: int,
        num_experts: int,
        top_k: int,
        rows: int = 1,
        up_splits: int = 2,
        down_splits: Optional[int] = None,
        math_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.LoFi,
        out_fp32: bool = False,
    ) -> None:
        if rows not in (1, 2, 4, 8, 16):
            raise ValueError(f"rows must be in (1,2,4,8,16), got {rows}")
        self.device = device
        self.w1_bank = w1_bank
        self.w2_bank = w2_bank
        self.latent = latent
        self.intermediate = intermediate
        self.num_experts = num_experts
        self.top_k = top_k
        self.rows = rows
        self.math_fidelity = math_fidelity
        self.out_fp32 = bool(out_fp32)
        self.tile_rows = min(rows, 8)
        self.row_groups = rows // self.tile_rows
        self.selected = rows * top_k
        self.metadata_width = ((self.selected + 1 + 31) // 32) * 32

        bank_cores = _bank_cores(device)
        banks = device.dram_grid_size().x
        if len(bank_cores) != banks or latent % (32 * banks) != 0 or intermediate % (32 * banks) != 0:
            raise ValueError(
                f"latent={latent}, intermediate={intermediate} must divide evenly into 32*banks ({32*banks})"
            )
        self.banks = banks
        self._bank_cores = bank_cores

        up_cols = intermediate // banks // 32
        if up_cols > _DOWN_ACCUMULATORS:
            raise ValueError(f"w1 per-bank cols {up_cols} > 4 FP32 DEST slots")

        down_cols = latent // banks // 32
        if down_splits is None:
            down_splits = next(
                (
                    s
                    for s in range(1, down_cols + 1)
                    if down_cols % s == 0 and (down_cols // s) * self.row_groups <= _DOWN_ACCUMULATORS
                ),
                None,
            )
        if down_splits is None or down_cols % down_splits != 0 or (down_cols // down_splits) * self.row_groups > _DOWN_ACCUMULATORS:
            raise ValueError(f"invalid down_splits={down_splits} for down_cols={down_cols}, row_groups={self.row_groups}")

        self.splits = (up_splits, down_splits)
        self._caches = [_CachedProgram(), _CachedProgram()]

    def alloc_buffers(self) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
        """Pre-allocate compact intermediate activation and output tensors in L1."""
        h_compact = ttnn.empty(
            [1, 1, self.selected * self.row_groups * self.banks, self.intermediate // self.banks * self.tile_rows],
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        out = ttnn.empty(
            [1, 1, self.rows, self.latent],
            dtype=ttnn.float32 if self.out_fp32 else ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        return h_compact, out

    def _build(self, x, selection, routing, out, resident, fused: bool):
        splits = self.splits[0 if fused else 1]
        _, vcs = _bank_args(self._bank_cores)
        workers = [
            (row[p], bank, p, (vc + p) & 0x3)
            for bank, (row, (_, vc)) in enumerate(zip(_bank_workers(self.device, self._bank_cores, splits), vcs))
            for p in range(splits)
        ]
        kt = (self.latent if fused else self.intermediate) // 32
        per_core_n = (self.intermediate if fused else self.latent) // self.banks // 32
        cols = per_core_n if fused else per_core_n // splits

        weight_tile = resident.get_tile()
        weight_bytes = weight_tile.get_tile_size(resident.dtype)
        block_bytes = kt * cols * weight_bytes
        page = _read_page(block_bytes, weight_bytes)
        # Keep L1 CB footprint comfortably under Blackhole's 1.5 MiB L1
        w_buffers = 3 if fused else (4 if cols > 1 else 6)

        row_tile = ttnn.TileDescriptor(ttnn.Tile([self.tile_rows, 32]))
        row_bytes = self.tile_rows * 64
        use_out_fp32 = (not fused) and self.out_fp32
        out_dt = ttnn.float32 if use_out_fp32 else ttnn.bfloat16
        out_row_bytes = self.tile_rows * (128 if use_out_fp32 else 64)
        out_tile_bytes = 4096 if use_out_fp32 else 2048
        cs = _row_ranges([core for core, *_ in workers])

        cbs = [
            _cb(cs, 0, ttnn.bfloat16, row_bytes, (1 if fused else 4) * self.row_groups * kt, row_tile),
            _cb(cs, 1, resident.dtype, weight_bytes, w_buffers * kt * cols, ttnn.TileDescriptor(weight_tile)),
            ttnn.CBDescriptor(
                total_size=self.metadata_width * 2,
                core_ranges=cs,
                format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.uint16, self.metadata_width * 2)],
            ),
            _scratch_cb(
                cs,
                3,
                kt * 2 * max(self.rows, 2) * 32 if fused else cols * out_tile_bytes,
            ),
            _cb(cs, 4, out_dt, out_row_bytes, (2 * cols if fused else cols * self.row_groups), row_tile),
        ]
        if fused:
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=self.rows * self.metadata_width * 2,
                    core_ranges=cs,
                    format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.bfloat16, self.rows * self.metadata_width * 2)],
                )
            )

        common = [
            ("k_tiles", kt),
            ("per_core_n", per_core_n),
            ("core_cols", cols),
            ("splits", splits),
            ("banks", self.banks),
            ("rows", self.rows),
            ("tile_rows", self.tile_rows),
            ("row_groups", self.row_groups),
            ("selected", self.selected),
            ("metadata_width", self.metadata_width),
            ("fused_act", int(fused)),
            ("out_fp32", int(use_out_fp32)),
            ("inter_tiles", self.intermediate // 32),
            ("num_experts", self.num_experts),
            ("use_static_vc", int(os.environ.get("NEMOCHONK_EXPERTS_STATIC_VC", "0"))),
        ]
        addrs = [t.buffer_address() for t in (x, selection, routing, out)]
        brisc_ct = []
        for t in (x, selection, routing, out):
            brisc_ct.extend(_accessor_args(t))

        kernel = UnifiedKernelDescriptor(
            kernel_source=str(_EXPERTS_KERNEL),
            core_ranges=cs,
            ncrisc_named_compile_time_args=common
            + [
                ("weight_addr", resident.buffer_address()),
                ("weight_page_bytes", page),
                ("weight_pages", block_bytes // page),
                ("weight_block_bytes", block_bytes),
                ("weight_expert_bytes", kt * per_core_n * weight_bytes),
                ("weight_buffers", w_buffers),
            ],
            brisc_compile_time_args=brisc_ct,
            brisc_named_compile_time_args=common,
            trisc_named_compile_time_args=common,
            trisc_compute_config=ttnn.ComputeConfigDescriptor(
                math_fidelity=self.math_fidelity,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
            ),
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=[(core, [bank, vc, part]) for core, bank, part, vc in workers],
                brisc_args=[(core, addrs + [bank, part]) for core, bank, part, _ in workers],
                trisc_args=[(core, [part]) for core, _, part, _ in workers],
            ),
        )
        return ttnn.ProgramDescriptor(kernels=kernel.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])

    def run(
        self,
        x: ttnn.Tensor,
        selection: ttnn.Tensor,
        routing: ttnn.Tensor,
        h_compact: ttnn.Tensor,
        out: ttnn.Tensor,
    ) -> ttnn.Tensor:
        if int(selection.shape[-1]) != self.metadata_width:
            raise ValueError(
                f"NemoChonkBatchedExperts(rows={self.rows}): selection.shape[-1]={int(selection.shape[-1])} "
                f"!= metadata_width={self.metadata_width} (out-of-bounds count read would hang device)"
            )
        if int(routing.shape[-2]) != self.rows or int(routing.shape[-1]) != self.metadata_width:
            raise ValueError(
                f"NemoChonkBatchedExperts(rows={self.rows}): routing.shape={tuple(routing.shape)} "
                f"does not match expected [..., {self.rows}, {self.metadata_width}]"
            )
        t1 = [x, selection, routing, h_compact, self.w1_bank]
        self._caches[0].run(t1, lambda: self._build(x, selection, routing, h_compact, self.w1_bank, True))
        t2 = [h_compact, selection, routing, out, self.w2_bank]
        self._caches[1].run(t2, lambda: self._build(h_compact, selection, routing, out, self.w2_bank, False))
        return out
