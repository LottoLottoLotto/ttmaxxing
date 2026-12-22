"""S3 NemoChonkGroupedExperts: full-tile (32-row) expert-grouped prefill using resident BFP8_B banks.

Adapted from P150 grouped_experts.py for NemoChonk's non-gated clamped_relu2 + BFP8_B w1_bank/w2_bank.
Each group processes up to 32 tokens routed to the same expert, streaming that expert's weights ONCE.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import ttnn

from ttmx.kernels.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedKernelDescriptor,
)
from ttmx.kernels.k1_moe import (
    _accessor_args,
    _bank_args,
    _bank_cores,
    _bank_workers,
    _cb,
    _read_page,
    _row_ranges,
    _scratch_cb,
)

_KERNELS_DIR = Path(__file__).resolve().parent / "src"
_KERNEL = _KERNELS_DIR / "nemochonk_grouped_experts_kernel.cpp"
_PACK_KERNEL = _KERNELS_DIR / "nemochonk_grouped_pack.cpp"
_COMBINE_KERNEL = _KERNELS_DIR / "nemochonk_grouped_combine.cpp"


def _workers(device, work: int):
    grid = device.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(min(work, grid.x * grid.y))]
    return cores, ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


_MOE_META_LIB = None
try:
    import ctypes as _ctypes
    _so_path = Path(__file__).resolve().parent / "_moe_meta_fast.so"
    if _so_path.exists():
        _MOE_META_LIB = _ctypes.CDLL(str(_so_path))
        _MOE_META_LIB.build_group_metadata_c.argtypes = [
            _ctypes.POINTER(_ctypes.c_int32),
            _ctypes.POINTER(_ctypes.c_uint16),
            _ctypes.c_int32,
            _ctypes.c_int32,
            _ctypes.c_int32,
            _ctypes.POINTER(_ctypes.c_int32),
            _ctypes.POINTER(_ctypes.c_int32),
            _ctypes.POINTER(_ctypes.c_int32),
            _ctypes.POINTER(_ctypes.c_int32),
        ]
except OSError:
    _MOE_META_LIB = None


def build_group_metadata_cpu(
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    num_experts: int = 512,
    valid_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build tiny UINT32 metadata tensors on CPU for device-side grouped pack & combine:
      - experts_meta [1, 1, 1, expert_width] uint32: [G, e_0, e_1, ..., e_{G-1}]
      - group_map    [1, 1, G, 64]           uint32: [32 token_ids (0xffffffff pad), 32 bf16_weight_bits]
      - inverse_idx  [1, 1, C, 32]           uint32: inverse[tok, k] = g*32 + r (0xffffffff for k>=K or tok>=valid_len)

    When `valid_len < C`: padded rows `valid_len .. C-1` are EXCLUDED from routing/grouping so they
    never enlarge the active expert union or change grouped matmul shapes, and their `inverse_idx`
    rows are filled with `-1` (`0xffffffffu`) so `grouped_combine` sums them to zero.
    """
    C, K = topk_ids.shape
    vlen = C if valid_len is None else int(valid_len)
    if not (1 <= vlen <= C):
        raise ValueError(f"build_group_metadata_cpu: invalid valid_len={vlen} for C={C}")
    if vlen < C:
        meta_v, gmap_v, inv_v, G_buf = build_group_metadata_cpu(
            topk_ids[:vlen], topk_w[:vlen], num_experts=num_experts, valid_len=None
        )
        inv_pad = torch.full((1, 1, C, 32), -1, dtype=torch.int32)
        inv_pad[:, :, :vlen, :] = inv_v
        return meta_v, gmap_v, inv_pad, G_buf
    if _MOE_META_LIB is not None and num_experts <= 1024:
        import ctypes as _ct
        ids_i32 = topk_ids.to(torch.int32).contiguous()
        wb_u16 = topk_w.to(torch.bfloat16).view(torch.uint16).contiguous()
        # Worst-case upper bound on G: min(C*K, num_experts + (C*K)//32)
        max_G = min(C * K, num_experts + (C * K) // 32 + 1)
        max_G_buf = max(128, ((max_G + 127) // 128) * 128)
        max_ew = max(1024, ((max_G + 1 + 1023) // 1024) * 1024)
        experts_meta_t = torch.zeros((1, 1, 1, max_ew), dtype=torch.int32)
        group_map_t = torch.empty((1, 1, max_G_buf, 64), dtype=torch.int32)
        inverse_t = torch.empty((1, 1, C, 32), dtype=torch.int32)
        G_c = _ct.c_int32(0)
        _MOE_META_LIB.build_group_metadata_c(
            _ct.cast(ids_i32.data_ptr(), _ct.POINTER(_ct.c_int32)),
            _ct.cast(wb_u16.data_ptr(), _ct.POINTER(_ct.c_uint16)),
            int(C), int(K), int(num_experts),
            _ct.cast(experts_meta_t.data_ptr(), _ct.POINTER(_ct.c_int32)),
            _ct.cast(group_map_t.data_ptr(), _ct.POINTER(_ct.c_int32)),
            _ct.cast(inverse_t.data_ptr(), _ct.POINTER(_ct.c_int32)),
            _ct.byref(G_c),
        )
        G = int(G_c.value)
        G_buf = max(128, ((G + 127) // 128) * 128)
        ew = max(1024, ((G + 1 + 1023) // 1024) * 1024)
        return (
            experts_meta_t[:, :, :, :ew].contiguous(),
            group_map_t[:, :, :G_buf, :].contiguous(),
            inverse_t,
            G_buf,
        )

    flat_e = topk_ids.reshape(-1).to(torch.int32).numpy()
    flat_wb = topk_w.reshape(-1).to(torch.bfloat16).view(torch.uint16).to(torch.int32).numpy()
    idx_all = np.arange(C * K, dtype=np.int32)
    flat_tok = idx_all // K
    flat_k = idx_all % K

    order = np.argsort(flat_e, kind="stable")
    e_s = flat_e[order]
    tok_s = flat_tok[order]
    k_s = flat_k[order]
    wb_s = flat_wb[order]

    counts = np.bincount(e_s, minlength=num_experts)
    n_g_per_e = (counts + 31) // 32
    G = int(n_g_per_e.sum())
    e_start_g = np.cumsum(n_g_per_e, dtype=np.int32) - n_g_per_e.astype(np.int32)
    e_start_pos = np.cumsum(counts, dtype=np.int32) - counts.astype(np.int32)

    pos_i = np.arange(C * K, dtype=np.int32)
    rel = pos_i - e_start_pos[e_s]
    g_of_i = e_start_g[e_s] + (rel >> 5)
    r_of_i = rel & 31

    G_buf = max(128, ((G + 127) // 128) * 128)
    group_map_np = np.zeros((G_buf, 64), dtype=np.int32)
    group_map_np[:, :32] = -1
    group_map_np[g_of_i, r_of_i] = tok_s
    group_map_np[g_of_i, 32 + r_of_i] = wb_s

    inverse_np = np.full((C, 32), -1, dtype=np.int32)
    inverse_np[tok_s, k_s] = (g_of_i << 5) | r_of_i

    group_experts = np.repeat(np.arange(num_experts, dtype=np.int32), n_g_per_e)
    expert_width = max(1024, ((G + 1 + 1023) // 1024) * 1024)
    experts_meta_np = np.zeros((1, 1, 1, expert_width), dtype=np.int32)
    experts_meta_np[0, 0, 0, 0] = G
    experts_meta_np[0, 0, 0, 1 : 1 + G] = group_experts

    return (
        torch.from_numpy(experts_meta_np),
        torch.from_numpy(group_map_np.reshape(1, 1, G_buf, 64)),
        torch.from_numpy(inverse_np.reshape(1, 1, C, 32)),
        G_buf,
    )


def grouped_pack(
    x_tile_bf16: ttnn.Tensor,
    group_map_u32: ttnn.Tensor,
    experts_meta_u32: ttnn.Tensor,
    G: int,
) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
    """Gather token rows from x_tile_bf16 [1,1,C,H] into tilized [1,1,G*32,H] BF16 + [1,1,G*32,32] weights."""
    device = x_tile_bf16.device()
    hidden = x_tile_bf16.shape[-1]
    width_tiles = hidden // 32
    expert_width = experts_meta_u32.shape[-1]

    rows_rm = ttnn.to_layout(x_tile_bf16, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    packed = ttnn.empty([1, 1, G * 32, hidden], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    weights = ttnn.empty([1, 1, G * 32, 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    cores, cs = _workers(device, G)
    tensors = [rows_rm, group_map_u32, experts_meta_u32, packed, weights]
    args = []
    for t in tensors:
        args.extend(_accessor_args(t))
    addresses = [t.buffer_address() for t in tensors]
    num_tokens = int(x_tile_bf16.shape[-2])
    if int(group_map_u32.shape[-2]) < G or int(group_map_u32.shape[-1]) != 64:
        raise ValueError(f"grouped_pack: group_map shape {tuple(group_map_u32.shape)} incompatible with G={G}")
    if int(experts_meta_u32.shape[-1]) < G:
        raise ValueError(f"grouped_pack: experts_meta width {int(experts_meta_u32.shape[-1])} < G ({G})")
    max_groups = min(G, expert_width - 1)
    max_groups_ct = 2048
    max_tokens_ct = 4096
    max_expert_width_ct = 4096
    if max_groups > max_groups_ct or num_tokens > max_tokens_ct or expert_width > max_expert_width_ct:
        raise ValueError(
            f"grouped_pack bounds exceed CT max: G={max_groups}/{max_groups_ct}, "
            f"tokens={num_tokens}/{max_tokens_ct}, ew={expert_width}/{max_expert_width_ct}"
        )
    runtime = [(c, addresses + [i, len(cores), max_groups, num_tokens, expert_width]) for i, c in enumerate(cores)]
    named = [
        ("width_tiles", width_tiles),
        ("max_groups_ct", max_groups_ct),
        ("max_tokens_ct", max_tokens_ct),
        ("max_expert_width_ct", max_expert_width_ct),
    ]
    kernel = UnifiedKernelDescriptor(
        kernel_source=str(_PACK_KERNEL),
        core_ranges=cs,
        brisc_compile_time_args=args,
        ncrisc_compile_time_args=args,
        brisc_named_compile_time_args=named,
        ncrisc_named_compile_time_args=named,
        trisc_named_compile_time_args=named,
        trisc_compute_config=ttnn.ComputeConfigDescriptor(),
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            brisc_args=runtime, ncrisc_args=runtime, trisc_args=runtime
        ),
    )
    tile = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
    def _buf(index, pages):
        return ttnn.CBDescriptor(
            total_size=pages * 2048, core_ranges=cs,
            format_descriptors=[ttnn.CBFormatDescriptor(index, ttnn.bfloat16, 2048, tile)],
        )
    cbs = [_buf(0, 2 * width_tiles), _buf(1, width_tiles), _scratch_cb(cs, 2, 2048), _scratch_cb(cs, 3, 2048), _scratch_cb(cs, 4, 4096)]
    prog = ttnn.ProgramDescriptor(kernels=kernel.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])
    ttnn.generic_op(tensors, prog)
    rows_rm.deallocate(False)
    return packed, weights


def grouped_combine(
    packed_out_fp32: ttnn.Tensor,
    inverse_u32: ttnn.Tensor,
    selected: int = 10,
) -> ttnn.Tensor:
    """Gather & sum `selected` FP32 rows per token -> RNE BF16 tilized [1,1,C,H] DRAM tensor."""
    device = packed_out_fp32.device()
    tokens = inverse_u32.shape[-2]
    hidden = packed_out_fp32.shape[-1]
    width_tiles = hidden // 32
    chunk = next(c for c in (4, 2, 1) if width_tiles % c == 0)
    items = ((tokens + 31) // 32) * (width_tiles // chunk)

    out = ttnn.empty([1, 1, tokens, hidden], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    rows_rm = ttnn.to_layout(packed_out_fp32, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    cores, cs = _workers(device, items)
    tensors = [rows_rm, inverse_u32, out]
    args = []
    for t in tensors:
        args.extend(_accessor_args(t))
    addresses = [t.buffer_address() for t in tensors]
    max_packed_rows = int(packed_out_fp32.shape[-2])
    max_packed_rows_ct = 2048 * 32
    max_tokens_ct = 4096
    if int(inverse_u32.shape[-1]) != 32:
        raise ValueError(f"grouped_combine: inverse_u32 last dim {int(inverse_u32.shape[-1])} != 32")
    if max_packed_rows > max_packed_rows_ct or int(tokens) > max_tokens_ct:
        raise ValueError(
            f"grouped_combine bounds exceed CT max: packed_rows={max_packed_rows}/{max_packed_rows_ct}, "
            f"tokens={tokens}/{max_tokens_ct}"
        )
    runtime = [(c, addresses + [i, len(cores), max_packed_rows, int(tokens)]) for i, c in enumerate(cores)]
    named = [
        ("width_tiles", width_tiles),
        ("selected", selected),
        ("chunk", chunk),
        ("max_packed_rows_ct", max_packed_rows_ct),
        ("max_tokens_ct", max_tokens_ct),
    ]

    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    unpack[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute.unpack_to_dest_mode = unpack

    kernel = UnifiedKernelDescriptor(
        kernel_source=str(_COMBINE_KERNEL),
        core_ranges=cs,
        brisc_compile_time_args=args,
        ncrisc_compile_time_args=args,
        brisc_named_compile_time_args=named,
        ncrisc_named_compile_time_args=named,
        trisc_named_compile_time_args=named,
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            brisc_args=runtime, ncrisc_args=runtime, trisc_args=runtime
        ),
    )
    tile = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
    def _buf(index, dtype, page, pages):
        return ttnn.CBDescriptor(
            total_size=page * pages, core_ranges=cs,
            format_descriptors=[ttnn.CBFormatDescriptor(index, dtype, page, tile)],
        )
    cbs = [
        _buf(0, ttnn.float32, 4096, 2 * selected * chunk),
        _scratch_cb(cs, 1, 4096),
        _buf(2, ttnn.bfloat16, 2048, chunk),
        _buf(16, ttnn.bfloat16, 2048, 2 * chunk),
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernel.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])
    ttnn.generic_op(tensors, prog)
    rows_rm.deallocate(False)
    return out


class NemoChonkGroupedExperts:
    """Project 32-row expert-grouped tiles using resident BFP8_B WIDTH_SHARDED DRAM w1_bank / w2_bank."""

    def __init__(
        self,
        device,
        w1_bank: ttnn.Tensor,
        w2_bank: ttnn.Tensor,
        *,
        latent: int = 768,
        intermediate: int = 1024,
        num_experts: int = 512,
        splits: int = 4,
    ) -> None:
        self.device = device
        self.w1_bank = w1_bank
        self.w2_bank = w2_bank
        self.latent = latent
        self.intermediate = intermediate
        self.num_experts = num_experts
        self.splits = splits
        self.cores = _bank_cores(device)
        self.banks = device.dram_grid_size().x
        assert len(self.cores) == self.banks
        assert latent % (32 * self.banks) == 0 and intermediate % (32 * self.banks) == 0
        self._programs = [None, None]
        self._signatures = [None, None]

    def _build(self, x, route_weights, experts, out, resident, fused: bool):
        kt = x.shape[-1] // 32
        nt = out.shape[-1] // 32
        per_bank_out = nt // self.banks
        # Pick largest divisor of kt in (16, 8, 4)
        subblock_k = next(s for s in (16, 8, 4, 2, 1) if kt % s == 0)
        weight_tile = resident.get_tile()
        weight_bytes = weight_tile.get_tile_size(resident.dtype)
        block_bytes = subblock_k * weight_bytes
        page = _read_page(block_bytes, weight_bytes)
        tile = ttnn.TileDescriptor(ttnn.Tile([32, 32]))
        output_bytes = out.get_tile().get_tile_size(out.dtype)
        _, vcs = _bank_args(self.cores)
        workers = [
            (row[p], bank, p, (vc + p) & 0x3)
            for bank, (row, (_, vc)) in enumerate(zip(_bank_workers(self.device, self.cores, self.splits), vcs))
            for p in range(self.splits)
        ]
        cs = _row_ranges([core for core, *_ in workers])
        cbs = [
            _cb(cs, 0, ttnn.bfloat16, 2048, kt, tile),
            _cb(cs, 1, resident.dtype, weight_bytes, 3 * subblock_k, ttnn.TileDescriptor(weight_tile)),
            _scratch_cb(cs, 2, 64),
            _scratch_cb(cs, 3, 64),
            _cb(cs, 4, out.dtype, output_bytes, 2, tile),
        ]
        if fused:
            cbs.append(_cb(cs, 5, ttnn.bfloat16, 2048, 1, tile))

        max_groups = min(int(x.shape[-2]) // 32, int(out.shape[-2]) // 32, max(int(experts.shape[-1]) - 1, 0))
        metadata_bytes = int(experts.shape[-1]) * 4
        max_groups_ct = 2048
        max_metadata_bytes_ct = 4096 * 4
        if max_groups > max_groups_ct or metadata_bytes > max_metadata_bytes_ct:
            raise ValueError(
                f"grouped_experts bounds exceed CT max: G={max_groups}/{max_groups_ct}, "
                f"metadata_bytes={metadata_bytes}/{max_metadata_bytes_ct}"
            )
        common = [
            ("num_tiles_k", kt),
            ("out_tiles", nt),
            ("per_bank_out", per_bank_out),
            ("subblock_k", subblock_k),
            ("fused_act", int(fused)),
            ("splits", self.splits),
            ("num_experts", self.num_experts),
            ("max_groups_ct", max_groups_ct),
        ]
        inputs = (x, experts, out, route_weights)
        runtime = [t.buffer_address() for t in inputs]
        brisc_ct = []
        for t in inputs:
            brisc_ct.extend(_accessor_args(t))
        w_addr = resident.buffer_address()
        kernel = UnifiedKernelDescriptor(
            kernel_source=str(_KERNEL),
            core_ranges=cs,
            ncrisc_named_compile_time_args=[
                *common,
                ("weight_block_bytes", block_bytes),
                ("weight_page_bytes", page),
                ("weight_pages", block_bytes // page),
            ],
            brisc_compile_time_args=brisc_ct,
            brisc_named_compile_time_args=[*common, ("max_metadata_bytes_ct", max_metadata_bytes_ct)],
            trisc_named_compile_time_args=common,
            trisc_compute_config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            ),
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=[(core, [bank, vc, part, w_addr, max_groups]) for core, bank, part, vc in workers],
                brisc_args=[(core, [*runtime, bank, part, max_groups, metadata_bytes]) for core, bank, part, _ in workers],
                trisc_args=[(core, [part, max_groups]) for core, _, part, _ in workers],
            ),
        )
        return ttnn.ProgramDescriptor(kernels=kernel.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])

    def _run(self, x, route_weights, experts, out, resident, fused: bool) -> ttnn.Tensor:
        idx = int(fused)
        tensors = [x, experts, out, route_weights, resident]
        sig = tuple((t.buffer_address(), tuple(t.padded_shape), str(t.dtype)) for t in tensors)
        if self._programs[idx] is None or sig != self._signatures[idx]:
            self._programs[idx] = self._build(x, route_weights, experts, out, resident, fused)
            self._signatures[idx] = sig
        ttnn.generic_op(tensors, self._programs[idx])
        return out

    def run(
        self,
        x_packed: ttnn.Tensor,
        route_packed: ttnn.Tensor,
        experts_meta: ttnn.Tensor,
        h_out: ttnn.Tensor,
        y_out: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """Run w1 (fused clamped_relu2 * route_weight -> BF16 h_out) then w2 (-> FP32 y_out)."""
        self._run(x_packed, route_packed, experts_meta, h_out, self.w1_bank, fused=True)
        self._run(h_out, route_packed, experts_meta, y_out, self.w2_bank, fused=False)
        return y_out
