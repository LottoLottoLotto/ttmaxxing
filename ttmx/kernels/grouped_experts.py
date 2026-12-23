"""S3 NemoChonkGroupedExperts: full-tile (32-row) expert-grouped prefill using resident BFP8_B banks.

Adapted from P150 grouped_experts.py for NemoChonk's non-gated clamped_relu2 + BFP8_B w1_bank/w2_bank.
Each group processes up to 32 tokens routed to the same expert, streaming that expert's weights ONCE.
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import ttnn

from ttmx.blocks.ops import env_flag
from ttmx.core.chunk_plan import PREPARED_CHUNK_LADDER
from ttmx.kernels.host_build import LIBRARY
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
_BATCH_KERNEL = _KERNELS_DIR / "nemochonk_expert_batches.cpp"
_PACK_KERNEL = _KERNELS_DIR / "nemochonk_grouped_pack.cpp"
_COMBINE_KERNEL = _KERNELS_DIR / "nemochonk_grouped_combine.cpp"


def _workers(device, work: int):
    grid = device.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(min(work, grid.x * grid.y))]
    return cores, ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _group_rows(G: int) -> int:
    """Rows of the group tensors for G groups: G is padded to a multiple of 128 to limit distinct shapes."""
    return max(128, ((G + 127) // 128) * 128)


def max_group_rows(C: int, K: int, num_experts: int) -> int:
    """Largest `_group_rows` that any routing of C tokens to K of `num_experts` experts can need."""
    return _group_rows(min(C * K, num_experts + (C * K) // 32 + 1))


# Must equal MOE_META_ABI in moe_meta_fast.c.
MOE_META_ABI = 2


def _load_moe_meta_lib() -> Tuple[Optional[ctypes.CDLL], str]:
    """Load the C routing helper. Returns (library, "") or (None, why the numpy fallback is used)."""
    if not LIBRARY.is_file():
        return None, f"{LIBRARY} is missing"
    try:
        lib = ctypes.CDLL(str(LIBRARY))
    except OSError as e:
        return None, f"cannot load {LIBRARY}: {e}"
    abi = getattr(lib, "moe_meta_abi", None)
    if abi is None or abi() != MOE_META_ABI:
        return None, f"{LIBRARY} was built from an older moe_meta_fast.c"
    ptr, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    lib.build_group_metadata_c.argtypes = [ptr, ptr, i32, i32, i32, ptr, ptr, ptr, ptr]
    lib.build_group_metadata_c.restype = None
    finish_out = [ptr, ptr, ptr, i32, ptr, ptr, ptr]
    lib.moe_finish_c.argtypes = [ptr, ptr, i32, i32, i32, i32, f32, *finish_out]
    lib.moe_finish_c.restype = None
    lib.moe_route_c.argtypes = [ptr, ptr, ptr, i32, i32, i32, i32, i32, f32, f32, ptr, ptr, ptr, *finish_out]
    lib.moe_route_c.restype = i32
    if not _weights_match_torch(lib):
        return None, f"{LIBRARY} does not reproduce this torch build's weight bits"
    return lib, ""


def _weights_match_torch(lib: ctypes.CDLL, rows: int = 64, K: int = 10, scale: float = 3.16) -> bool:
    """The C weights depend on torch's summation order, which a new torch version could change."""
    scores = torch.rand((rows, K), generator=torch.Generator().manual_seed(0))
    ids = torch.arange(K, dtype=torch.int32).repeat(rows, 1)
    weights, weights_bf16 = torch.zeros_like(scores), torch.zeros((rows, K), dtype=torch.uint16)
    meta, inverse = torch.zeros(1024, dtype=torch.int32), torch.zeros((rows, 32), dtype=torch.int32)
    group_map, G = torch.zeros((max_group_rows(rows, K, K), 64), dtype=torch.int32), ctypes.c_int32(0)
    lib.moe_finish_c(
        ids.data_ptr(), scores.data_ptr(), rows, rows, K, K, scale, weights.data_ptr(), weights_bf16.data_ptr(),
        meta.data_ptr(), meta.numel(), group_map.data_ptr(), inverse.data_ptr(), ctypes.byref(G),
    )
    expected = scores / scores.sum(dim=-1, keepdim=True) * scale
    return torch.equal(weights, expected) and torch.equal(
        weights_bf16, expected.to(torch.bfloat16).view(torch.uint16)
    )


_MOE_META_LIB, _MOE_META_FALLBACK_REASON = _load_moe_meta_lib()


def moe_meta_backend() -> str:
    """Return "c", or "numpy" when the C routing helper is not usable."""
    return "numpy" if _MOE_META_LIB is None else "c"


def warn_if_numpy_moe_meta() -> None:
    if _MOE_META_LIB is None:
        print(
            f"WARNING: MoE prefill metadata falls back to numpy ({_MOE_META_FALLBACK_REASON}). "
            "Prefill will be several ms slower per MoE layer. Run `make host-kernels` and restart.",
            file=sys.stderr, flush=True,
        )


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
        ids_i32 = topk_ids.to(torch.int32).contiguous()
        wb_u16 = topk_w.to(torch.bfloat16).view(torch.uint16).contiguous()
        max_G_buf = max_group_rows(C, K, num_experts)
        max_ew = max(1024, ((max_G_buf + 1 + 1023) // 1024) * 1024)
        experts_meta_t = torch.zeros((1, 1, 1, max_ew), dtype=torch.int32)
        group_map_t = torch.empty((1, 1, max_G_buf, 64), dtype=torch.int32)
        inverse_t = torch.empty((1, 1, C, 32), dtype=torch.int32)
        G_c = ctypes.c_int32(0)
        _MOE_META_LIB.build_group_metadata_c(
            ids_i32.data_ptr(), wb_u16.data_ptr(), int(C), int(K), int(num_experts),
            experts_meta_t.data_ptr(), group_map_t.data_ptr(), inverse_t.data_ptr(), ctypes.byref(G_c),
        )
        G = int(G_c.value)
        G_buf = _group_rows(G)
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

    G_buf = _group_rows(G)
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


class PrefillRouteBuffers:
    """Host and device buffers for one prefill chunk's routing, shared by all MoE layers.

    Everything is allocated once at model load, so routing a chunk allocates no device memory while traces are live.
    A layer's upload overwrites the previous layer's metadata; the command queue runs it after that layer's programs.
    """

    META_WIDTHS = (1024, 2048)

    def __init__(
        self,
        mesh_device,
        num_experts: int = 512,
        topk: int = 10,
        candidates: int = 32,
        chunk_sizes: Sequence[int] = PREPARED_CHUNK_LADDER,
    ) -> None:
        self.num_experts, self.topk, self.candidates = num_experts, topk, candidates
        self.chunk_sizes = tuple(chunk_sizes)
        self._mapper = ttnn.ReplicateTensorToMesh(mesh_device)
        C = max(self.chunk_sizes)
        max_g = max_group_rows(C, topk, num_experts)
        if max_g + 1 > self.META_WIDTHS[-1]:
            raise ValueError(f"PrefillRouteBuffers: {max_g} groups do not fit {self.META_WIDTHS[-1]} metadata entries")

        self.full_logits = torch.zeros((C, num_experts), dtype=torch.float32)
        self.cand_scores = torch.zeros((C, candidates), dtype=torch.float32)
        self.ids = torch.zeros((C, topk), dtype=torch.int32)
        self.scores = torch.zeros((C, topk), dtype=torch.float32)
        self.weights = torch.zeros((C, topk), dtype=torch.float32)
        self.weights_bf16 = torch.zeros((C, topk), dtype=torch.uint16)
        self.unproven = torch.zeros(C, dtype=torch.int32)
        # Same contents as build_group_metadata_cpu; group_map rows past the current group count are stale.
        self.experts_meta = torch.zeros((1, self.META_WIDTHS[-1]), dtype=torch.int32)
        self.group_map = torch.zeros((max_g, 64), dtype=torch.int32)
        self.inverse_idx = torch.zeros((C, 32), dtype=torch.int32)

        def device_buffer(rows: int, width: int):
            return ttnn.from_torch(
                torch.zeros((1, 1, rows, width), dtype=torch.uint32), device=mesh_device, dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._mapper,
            )

        self._meta_tt = {w: device_buffer(1, w) for w in self.META_WIDTHS}
        self._group_map_tt = {c: device_buffer(max_group_rows(c, topk, num_experts), 64) for c in self.chunk_sizes}
        self._inverse_tt = {c: device_buffer(c, 32) for c in self.chunk_sizes}

    def finish(self, rows: int, C: int, routed_scale: float) -> int:
        """Weights and metadata from `ids` and `scores` of the first `rows` rows. Returns the padded group count."""
        if _MOE_META_LIB is not None:
            G = ctypes.c_int32(0)
            _MOE_META_LIB.moe_finish_c(
                self.ids.data_ptr(), self.scores.data_ptr(), rows, C, self.topk, self.num_experts, routed_scale,
                *self._finish_outputs(), ctypes.byref(G),
            )
            return _group_rows(G.value)
        scores = self.scores[:rows]
        self.weights[:rows] = scores / scores.sum(dim=-1, keepdim=True) * routed_scale
        meta, group_map, inverse, G_buf = build_group_metadata_cpu(
            self.ids[:rows], self.weights[:rows], self.num_experts
        )
        self.experts_meta.zero_()[:, : meta.shape[-1]] = meta[0, 0]
        self.group_map[:G_buf] = group_map[0, 0]
        self.inverse_idx[:C].fill_(-1)[:rows] = inverse[0, 0]
        return G_buf

    def route(self, cand_ids: torch.Tensor, router_biases: torch.Tensor, C: int, cutoff_margin: float,
              routed_scale: float) -> Tuple[torch.Tensor, int]:
        """Select from `cand_ids` and `cand_scores` and, if every row was decided, build weights and metadata.

        Returns (undecided rows, padded group count). If there are undecided rows, fill their `ids` and `scores` and
        call `finish`. Needs the C helper.
        """
        rows, G = cand_ids.shape[0], ctypes.c_int32(0)
        n = _MOE_META_LIB.moe_route_c(
            cand_ids.data_ptr(), self.cand_scores.data_ptr(), router_biases.data_ptr(), rows, C, self.candidates,
            self.topk, self.num_experts, cutoff_margin, routed_scale,
            self.ids.data_ptr(), self.scores.data_ptr(), self.unproven.data_ptr(),
            *self._finish_outputs(), ctypes.byref(G),
        )
        if n < 0:
            raise RuntimeError(f"router candidates from the device contain an expert id >= {self.num_experts}")
        return self.unproven[:n].to(torch.int64), _group_rows(G.value)

    def place_rows(self, where: torch.Tensor, C: int) -> None:
        """The metadata counts the routed rows 0, 1, ...; make them the rows `where` of a chunk of C."""
        groups = int(self.experts_meta[0, 0])
        tokens = self.group_map[:groups, :32]
        row = torch.cat([where.to(torch.int32), torch.tensor([-1], dtype=torch.int32)])  # -1 stays -1
        tokens.copy_(row[tokens.long()])
        inverse = self.inverse_idx[: len(where)].clone()
        self.inverse_idx[:C].fill_(-1)[where] = inverse

    def _finish_outputs(self):
        return (
            self.weights.data_ptr(), self.weights_bf16.data_ptr(), self.experts_meta.data_ptr(),
            self.experts_meta.shape[-1], self.group_map.data_ptr(), self.inverse_idx.data_ptr(),
        )

    def device_buffers(self, C: int, groups: Optional[int] = None):
        """(experts_meta, group_map, inverse_idx) that `upload` writes for a chunk of C rows with that many groups. Up to
        1,023 groups, more than 128 rows can need, the buffers do not depend on it."""
        width = next(w for w in self.META_WIDTHS if (groups or 0) + 1 <= w)
        return self._meta_tt[width], self._group_map_tt[C], self._inverse_tt[C]

    def upload(self, C: int):
        """Write the metadata into the fixed device buffers; return (experts_meta, group_map, inverse_idx)."""
        out = self.device_buffers(C, int(self.experts_meta[0, 0]))
        width = int(out[0].shape[-1])
        for host, dev in zip((self.experts_meta[:, :width], self.group_map, self.inverse_idx), out):
            rows = host[: dev.shape[2]].view(torch.uint32)[None, None]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(rows, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._mapper), dev
            )
        return out

    def deallocate(self) -> None:
        for group in (self._meta_tt, self._group_map_tt, self._inverse_tt):
            for t in group.values():
                t.deallocate(True)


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


# Columns per page of the row-major expert output, `block_columns` in nemochonk_expert_batches.cpp.
BLOCK_COLUMNS = 4


def grouped_combine(
    packed_out_fp32: ttnn.Tensor,
    inverse_u32: ttnn.Tensor,
    selected: int = 10,
) -> ttnn.Tensor:
    """Gather & sum `selected` FP32 rows per token -> RNE BF16 tilized [1,1,C,H] DRAM tensor.

    `packed_out_fp32` holds the expert outputs as tiles [1, 1, G*32, H], or row-major in blocks as
    `NemoChonkExpertBatches(rows=True)` writes them: [1, G, H / 128, 32 * 128].
    """
    device = packed_out_fp32.device()
    tokens = inverse_u32.shape[-2]
    blocked = packed_out_fp32.layout == ttnn.ROW_MAJOR_LAYOUT
    if blocked:
        _, groups, blocks, _ = packed_out_fp32.shape
        hidden, max_packed_rows, chunk = int(blocks) * BLOCK_COLUMNS * 32, int(groups) * 32, BLOCK_COLUMNS
    else:
        hidden, max_packed_rows = packed_out_fp32.shape[-1], int(packed_out_fp32.shape[-2])
        chunk = next(c for c in (4, 2, 1) if (hidden // 32) % c == 0)
    width_tiles = hidden // 32
    items = ((tokens + 31) // 32) * (width_tiles // chunk)

    out = ttnn.empty([1, 1, tokens, hidden], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    rows_rm = packed_out_fp32
    if not blocked:
        rows_rm = ttnn.to_layout(packed_out_fp32, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    cores, cs = _workers(device, items)
    tensors = [rows_rm, inverse_u32, out]
    args = []
    for t in tensors:
        args.extend(_accessor_args(t))
    addresses = [t.buffer_address() for t in tensors]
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
        ("blocked_rows", int(blocked)),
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
    if not blocked:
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


EXPERT_BATCH_SIZES = (1, 2, 4, 8)
MAX_SERVER_EXPERT_BATCH = 4  # the kernel's buffers for 8 overlap the L1 tensors of the server's decode runners


def expert_batch() -> int:
    """TTMX_EXPERT_BATCH: most token groups that share one read of their expert's weights; 0 (default) is off."""
    raw = os.environ.get("TTMX_EXPERT_BATCH", "0").strip() or "0"
    if raw not in ("0", *map(str, EXPERT_BATCH_SIZES)):
        raise ValueError(f"TTMX_EXPERT_BATCH={raw!r}: expected 0 or one of {EXPERT_BATCH_SIZES}")
    return int(raw)


def expert_rows() -> bool:
    """TTMX_EXPERT_ROWS: batched experts write row-major output, so `grouped_combine` needs no untilize."""
    rows = env_flag("TTMX_EXPERT_ROWS")
    if rows and not expert_batch():
        raise ValueError("TTMX_EXPERT_ROWS needs TTMX_EXPERT_BATCH")
    return rows


def check_server_expert_flags() -> None:
    """Raise if the server cannot run with these flags; otherwise its first long prompt would fail."""
    if expert_batch() > MAX_SERVER_EXPERT_BATCH:
        raise ValueError(
            f"TTMX_EXPERT_BATCH={expert_batch()} needs more L1 memory than the server leaves free: "
            f"use TTMX_EXPERT_BATCH={MAX_SERVER_EXPERT_BATCH}"
        )
    expert_rows()


class NemoChonkExpertBatches:
    """w1 -> activation * route weight -> w2 for whole batches of groups, one core per batch (one launch).

    Bit-identical to `NemoChonkGroupedExperts`, which reads the weights again for every group, reads every input tile
    on eight cores and sends the hidden activations through DRAM. The protocol is described in the kernel source.
    With `rows=True` the same values are written row-major in blocks of 4 columns, see `grouped_combine`.
    """

    MAX_GROUPS = 2047
    META_BYTES = 8192
    # The kernel's buffers must fit beside the 64 KB L1_SMALL region and the kernel binaries in 1.5 MB. Tensors that
    # live in L1 at launch are checked by tt-metal, which refuses the program if a buffer would overlap them.
    L1_BUDGET = 1_200_000

    def __init__(
        self,
        device,
        w1_bank: ttnn.Tensor,
        w2_bank: ttnn.Tensor,
        *,
        max_batch: int,
        latent: int = 768,
        intermediate: int = 1024,
        num_experts: int = 512,
        rows: bool = False,
        max_workers: Optional[int] = None,
    ) -> None:
        if max_batch not in EXPERT_BATCH_SIZES:
            raise ValueError(f"max_batch={max_batch}: expected one of {EXPERT_BATCH_SIZES}")
        grid = device.compute_with_storage_grid_size()
        self.device, self.w1_bank, self.w2_bank = device, w1_bank, w2_bank
        self.max_batch, self.num_experts, self.rows = max_batch, num_experts, rows
        self.banks = device.dram_grid_size().x
        self.latent, self.hidden = latent // 32, intermediate // 32
        self.cores, self.core_set = _workers(device, min(max_workers or grid.x * grid.y, grid.x * grid.y))
        if latent % (32 * self.banks) or intermediate % (32 * self.banks):
            raise ValueError(f"latent={latent}, intermediate={intermediate}: not whole tiles on {self.banks} banks")
        if w1_bank.dtype != ttnn.bfloat8_b or w2_bank.dtype != ttnn.bfloat8_b:
            raise ValueError("expert weights must be BFP8_B")
        self.weight_tile_bytes = w1_bank.get_tile().get_tile_size(w1_bank.dtype)
        self.cb_pages = self.plan_buffers(self.latent, self.hidden, max_batch, self.weight_tile_bytes, rows)
        self._program = None
        self._signature = None

    @classmethod
    def plan_buffers(cls, latent: int, hidden: int, batch: int, weight_tile_bytes: int, rows: bool = False) -> dict:
        """{cb index: (pages, page bytes)}, checked against the L1 budget and for pushes that never wrap mid-column."""
        # Weight columns are `latent` tiles for w1 and `hidden` for w2. Both must divide the buffer, and each stage
        # (hidden * latent tiles) must end where it began, or a column would run past the end of the buffer.
        step = math.lcm(latent, hidden)
        weights = step * math.ceil(2 * max(latent, hidden) / step)
        if (latent * hidden) % weights:
            raise ValueError(f"no weight buffer size fits columns of {latent} and {hidden} tiles")
        pages = {
            0: (batch * latent, 2048),  # x
            1: (weights, weight_tile_bytes),
            2: (1, 64),  # batch for the weight reader
            3: (1, 64),  # batch for compute
            4: ((BLOCK_COLUMNS if rows else 2) * batch, 4096),  # y
            5: (batch, 2048),  # route weights
            6: (batch * hidden, 2048),  # hidden activations
            7: (1, cls.META_BYTES),
        }
        total = sum(n * size for n, size in pages.values())
        if total > cls.L1_BUDGET:
            raise ValueError(f"batches of {batch} groups need {total} bytes of L1 per core, over {cls.L1_BUDGET}")
        if rows:
            # Tiles waiting to be untilized, in x's memory: x is always empty while they exist (see the kernel).
            x_bytes, block_pages = batch * latent * 2048, batch * BLOCK_COLUMNS
            if x_bytes % (block_pages * 4096):
                raise ValueError(f"x of {latent} tiles per group cannot hold whole blocks of {BLOCK_COLUMNS} columns")
            pages[8] = (x_bytes // 4096, 4096)
        return pages

    def _build(self, x, route_weights, experts_meta, y_out):
        tile = ttnn.TileDescriptor(ttnn.Tile([32, 32]))
        formats = {0: ttnn.bfloat16, 1: self.w1_bank.dtype, 4: ttnn.float32, 5: ttnn.bfloat16, 6: ttnn.bfloat16}
        cbs = [
            _cb(self.core_set, i, formats[i], size, pages, tile) if i in formats
            else _scratch_cb(self.core_set, i, pages * size)
            for i, (pages, size) in self.cb_pages.items() if i != 8
        ]
        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, dst_full_sync_en=False
        )
        if self.rows:
            cbs[0].format_descriptors = [  # buffers 0 and 8 share their memory
                ttnn.CBFormatDescriptor(0, ttnn.bfloat16, 2048, tile), ttnn.CBFormatDescriptor(8, ttnn.float32, 4096, tile)
            ]
            unpack = [ttnn.UnpackToDestMode.Default] * 64
            unpack[8] = ttnn.UnpackToDestMode.UnpackToDestFp32  # untilize must not round
            compute.unpack_to_dest_mode = unpack
        y_groups, y_width = int(y_out.shape[-2]) // 32, int(y_out.shape[-1])
        if self.rows:
            y_groups, y_width = int(y_out.shape[1]), int(y_out.shape[2]) * BLOCK_COLUMNS * 32
        max_groups = min(int(x.shape[-2]) // 32, y_groups, int(experts_meta.shape[-1]) - 1)
        meta_bytes = int(experts_meta.shape[-1]) * 4
        if not 1 <= max_groups <= self.MAX_GROUPS or meta_bytes > self.META_BYTES:
            raise ValueError(f"expert batches: {max_groups} groups or {meta_bytes} metadata bytes are out of range")
        widths = (int(x.shape[-1]), y_width, int(route_weights.shape[-1]))
        if widths != (self.latent * 32, self.latent * 32, 32) or int(route_weights.shape[-2]) < max_groups * 32:
            raise ValueError(f"expert batches: unexpected widths {widths} or too few route weights")
        common = [
            ("latent_tiles", self.latent),
            ("hidden_tiles", self.hidden),
            ("banks", self.banks),
            ("max_batch_groups", self.max_batch),
            ("max_groups_ct", self.MAX_GROUPS),
            ("rows_out", int(self.rows)),
        ]
        inputs = (x, experts_meta, y_out, route_weights)
        addresses = [t.buffer_address() for t in inputs]
        weights = [self.w1_bank.buffer_address(), self.w2_bank.buffer_address()]
        workers = list(enumerate(self.cores))
        kernel = UnifiedKernelDescriptor(
            kernel_source=str(_BATCH_KERNEL),
            core_ranges=self.core_set,
            brisc_compile_time_args=[a for t in inputs for a in _accessor_args(t)],
            brisc_named_compile_time_args=[
                *common, ("num_experts", self.num_experts), ("max_metadata_bytes_ct", self.META_BYTES)
            ],
            ncrisc_named_compile_time_args=[*common, ("weight_tile_bytes", self.weight_tile_bytes)],
            trisc_named_compile_time_args=common,
            trisc_compute_config=compute,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                brisc_args=[(c, [*addresses, i, len(workers), max_groups, meta_bytes]) for i, c in workers],
                ncrisc_args=[(c, [*weights, i]) for i, c in workers],
                trisc_args=[(c, [i]) for i, c in workers],
            ),
        )
        return ttnn.ProgramDescriptor(kernels=kernel.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])

    def empty_output(self, groups: int) -> ttnn.Tensor:
        """An uninitialized output tensor for `groups` groups, in the layout this instance writes."""
        width = self.latent * 32
        shape = [1, groups, width // (BLOCK_COLUMNS * 32), 32 * BLOCK_COLUMNS * 32] if self.rows else [1, 1, groups * 32, width]
        return ttnn.empty(
            shape, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT if self.rows else ttnn.TILE_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def run(self, x_packed, route_packed, experts_meta, y_out) -> ttnn.Tensor:
        """Write the FP32 expert outputs of every group in `experts_meta` to `y_out`; other rows are left as they are."""
        tensors = [x_packed, experts_meta, y_out, route_packed, self.w1_bank, self.w2_bank]
        signature = tuple((t.buffer_address(), tuple(t.padded_shape), str(t.dtype)) for t in tensors)
        if signature != self._signature:
            self._program = self._build(x_packed, route_packed, experts_meta, y_out)
            self._signature = signature
        ttnn.generic_op(tensors, self._program)
        return y_out
