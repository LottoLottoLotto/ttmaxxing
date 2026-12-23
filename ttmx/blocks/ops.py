"""Stock-ttnn-only primitive ops and weight helpers for NemoChonk-Nano-95B on 2x P300c (1x4 Ring).

Rules:
  - 100% stock ttnn ops ONLY (zero custom kernels, zero generic_op, zero overlay).
  - FP32 for wide residual streams, RMSNorm, LayerNorm, GDP state S, and LM head logits.
  - BF16 exact for non-expert linear weights; BFP8_B (100.0% bit-exact from MXFP4) for routed experts.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
import ttnn


def env_flag(name: str, default: bool = False) -> bool:
    """Whether an environment flag is set."""
    return os.environ.get(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


def col_mapper(mesh_device):
    return ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(None, -1))


def row_mapper(mesh_device):
    return ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(None, -2))


def rep_mapper(mesh_device):
    return ttnn.ReplicateTensorToMesh(mesh_device)


_MCAST_CACHE: dict[tuple[int, int, int, int], object] = {}


def make_1d_mcast_cfg(K: int, N: int, grid_x: int = 11, grid_y: int = 10, in0_block_w: int = 4):
    """Stock 11x10 1D-mcast MatmulMultiCoreReuseMultiCast1DProgramConfig for M=1 decode."""
    key = (K, N, grid_x, grid_y, in0_block_w)
    if key in _MCAST_CACHE:
        return _MCAST_CACHE[key]
    Kt = K // 32
    Nt = N // 32
    ncores = grid_x * grid_y
    per_core_N = max(1, (Nt + ncores - 1) // ncores)
    bw = min(in0_block_w, Kt)
    while Kt % bw != 0 and bw > 1:
        bw -= 1
    out_subblock_w = min(4, per_core_N)
    while per_core_N % out_subblock_w != 0 and out_subblock_w > 1:
        out_subblock_w -= 1
    cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(grid_x, grid_y),
        in0_block_w=bw,
        out_subblock_h=1,
        out_subblock_w=out_subblock_w,
        per_core_M=1,
        per_core_N=per_core_N,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )
    _MCAST_CACHE[key] = cfg
    return cfg


def to_sharded_rmsnorm_weight(mesh_device, w_1d: torch.Tensor):
    """Upload 1D RMSNorm weight [D] as [1, 1, D/32, 32] BF16 ROW_MAJOR for width-sharded ttnn.rms_norm."""
    w = w_1d.to(torch.bfloat16).reshape(1, 1, -1, 32)
    return ttnn.from_torch(
        w,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=rep_mapper(mesh_device),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def make_sharded_rmsnorm_cfg(hidden_size: int = 3072, gx: int = 6, gy: int = 2):
    """Width-sharded multi-core RMSNorm config (for dim=3072: 6x2=12 cores, 8 tiles/core)."""
    assert (hidden_size // 32) % (gx * gy) == 0
    block_w = (hidden_size // 32) // (gx * gy)
    sh_mem = ttnn.create_sharded_memory_config(
        shape=(32, hidden_size // (gx * gy)),
        core_grid=ttnn.CoreGrid(x=gx, y=gy),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    ln_cfg = ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=[gx, gy],
        subblock_w=1,
        block_h=1,
        block_w=block_w,
        inplace=False,
    )
    return sh_mem, ln_cfg


def sharded_rmsnorm_decode(x, weight_rm, eps: float, sh_mem, ln_cfg, norm_cfg, out_dtype=ttnn.bfloat16):
    """Fast 1-op width-sharded FP32-acc decode RMSNorm -> L1 output."""
    x_sh = ttnn.to_memory_config(x, sh_mem, dtype=ttnn.bfloat16)
    y_sh = ttnn.rms_norm(x_sh, weight=weight_rm, epsilon=eps, program_config=ln_cfg, compute_kernel_config=norm_cfg)
    x_sh.deallocate(True)
    y = ttnn.sharded_to_interleaved(y_sh, ttnn.L1_MEMORY_CONFIG, output_dtype=out_dtype)
    y_sh.deallocate(True)
    return y


def make_compute_configs(mesh_device):
    """Explicit compute kernel configs (never rely on ttnn defaults)."""
    arch = mesh_device.arch()
    hifi4_fp32 = ttnn.init_device_compute_kernel_config(
        arch,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    hifi2_fp32 = ttnn.init_device_compute_kernel_config(
        arch,
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    return {"hifi4_fp32": hifi4_fp32, "hifi2_fp32": hifi2_fp32}


_BF16_AR = os.environ.get("NEMOCHONK_BF16_AR", "0") == "1"
_ONESHOT_AR_ENV = os.environ.get("NEMOCHONK_ONESHOT_AR", "1") == "1"
_ONESHOT_POOLS: dict = {}


def _supports_oneshot_ar() -> bool:
    doc = getattr(getattr(ttnn, "experimental", None), "all_reduce_async", None)
    return bool(doc is not None and "one_shot" in (getattr(doc, "__doc__", "") or ""))


def init_oneshot_ar_pool(md) -> None:
    """Pre-allocate persistent L1 WIDTH_SHARDED buffers + global semaphore for v0.86.0 one_shot all_reduce_async."""
    if not (_ONESHOT_AR_ENV and _supports_oneshot_ar()):
        return
    key = id(md)
    if key in _ONESHOT_POOLS:
        return
    rep = ttnn.ReplicateTensorToMesh(md)
    grid = md.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    sem = ttnn.create_global_semaphore(md, all_cores, 0)
    entries = {}
    # Place 3072-width pool on 32 cores (8x4, 3 tiles/core = 48 KB/core) and 768-width pool on
    # 12 cores (6x2, 2 tiles/core = 32 KB/core) — halves per-core L1 so 33K softmax has +48 KB headroom!
    active_dt = ttnn.bfloat16 if _BF16_AR else ttnn.float32
    for width, x1, y0, y1, n_cores in ((3072, 7, 6, 9, 32), (768, 5, 4, 5, 12)):
        sg = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, y0), ttnn.CoreCoord(x1, y1))})
        in_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
            ttnn.ShardSpec(sg, (32, width // n_cores), ttnn.ShardOrientation.ROW_MAJOR),
        )
        buf_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
            ttnn.ShardSpec(sg, (32 * 4, width // n_cores), ttnn.ShardOrientation.ROW_MAJOR),
        )
        buf = ttnn.from_torch(
            torch.zeros(1, 1, 128, width, dtype=torch.float32),
            dtype=active_dt, layout=ttnn.TILE_LAYOUT, device=md,
            memory_config=buf_mem, mesh_mapper=rep,
        )
        entries[(width, active_dt)] = (in_mem, buf)
    _ONESHOT_POOLS[key] = {"md": md, "sem": sem, "entries": entries}


def deallocate_oneshot_ar_pool(md) -> None:
    pool = _ONESHOT_POOLS.pop(id(md), None)
    if pool is not None:
        for _, buf in pool["entries"].values():
            buf.deallocate(True)


def all_reduce_tp(
    tensor,
    *,
    consume_input: bool,
    num_links: int = 2,
    topology=ttnn.Topology.Ring,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
):
    """TP=4 Ring all-reduce on cluster_axis=1.

    `consume_input` is required and explicit: if True, `tensor` is deallocated after reduction;
    if False, `tensor` remains live and owned by the caller.
    On v0.86.0+, L1 decode tensors ([1, 1, <=32, 3072|768]) automatically use persistent-buffer
    `all_reduce_async(..., one_shot=True, fp32_dest_acc=True, num_links=2)` (~1.81 ms/100 FP32 vs 2.73 ms stock).
    """
    use_bf16 = _BF16_AR and tensor.dtype == ttnn.float32
    md = tensor.device()
    pool = _ONESHOT_POOLS.get(id(md)) if md is not None else None
    if (
        pool is not None
        and memory_config == ttnn.L1_MEMORY_CONFIG
        and topology == ttnn.Topology.Ring
        and tensor.layout == ttnn.TILE_LAYOUT
        and len(tensor.shape) == 4
        and tensor.shape[0] == 1
        and tensor.shape[1] == 1
        and tensor.shape[2] <= 32
    ):
        width = int(tensor.shape[3])
        wire_dt = ttnn.bfloat16 if use_bf16 else tensor.dtype
        entry = pool["entries"].get((width, wire_dt))
        if entry is not None:
            in_mem, buf_sh = entry
            if use_bf16:
                t_in = ttnn.typecast(tensor, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
                if consume_input:
                    tensor.deallocate(False)
                x_sh = ttnn.to_memory_config(t_in, in_mem)
                t_in.deallocate(True)
            else:
                x_sh = ttnn.to_memory_config(tensor, in_mem)
                if consume_input:
                    tensor.deallocate(False)
            y_sh = ttnn.experimental.all_reduce_async(
                x_sh, buf_sh,
                cluster_axis=1, mesh_device=md,
                multi_device_global_semaphore=pool["sem"],
                num_links=2, memory_config=in_mem,
                topology=ttnn.Topology.Ring,
                fp32_dest_acc=True, one_shot=True,
            )
            x_sh.deallocate(True)
            y_il = ttnn.to_memory_config(y_sh, ttnn.L1_MEMORY_CONFIG)
            y_sh.deallocate(True)
            if use_bf16:
                out = ttnn.typecast(y_il, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
                y_il.deallocate(True)
                return out
            return y_il

    # On v0.86.0+, ttnn.all_reduce caches 128 B/bank of L1_SMALL GlobalSemaphores per distinct
    # logical shape (65536 B / 128 B = 512 shapes max -> OOM after ~170 distinct prefill lengths).
    # Padding untraced prefill heights (M > 4, M % 32 != 0) to tile multiples bounds distinct
    # shapes by 32x (< 32 KB L1_SMALL forever) and is 100% bit-exact.
    pad_m_orig = None
    src = tensor
    src_owned = False
    if (
        _supports_oneshot_ar()
        and tensor.layout == ttnn.TILE_LAYOUT
        and len(tensor.shape) == 4
        and int(tensor.shape[2]) > 4
        and int(tensor.shape[2]) % 32 != 0
    ):
        pad_m_orig = int(tensor.shape[2])
        m_pad = ((pad_m_orig + 31) // 32) * 32
        src = ttnn.pad(tensor, [(0, 0), (0, 0), (0, m_pad - pad_m_orig), (0, 0)], 0.0)
        src_owned = True
        if consume_input:
            tensor.deallocate(False)

    if use_bf16:
        t_bf = ttnn.typecast(src, ttnn.bfloat16, memory_config=memory_config)
        if src_owned:
            src.deallocate(True)
        elif consume_input:
            tensor.deallocate(False)
        out_bf = ttnn.all_reduce(
            t_bf,
            cluster_axis=1,
            num_links=num_links,
            topology=topology,
            memory_config=memory_config,
        )
        t_bf.deallocate(True)
        out = ttnn.typecast(out_bf, ttnn.float32, memory_config=memory_config)
        out_bf.deallocate(True)
    else:
        out = ttnn.all_reduce(
            src,
            cluster_axis=1,
            num_links=num_links,
            topology=topology,
            memory_config=memory_config,
        )
        if src_owned:
            src.deallocate(True)
        elif consume_input:
            tensor.deallocate(False)

    if pad_m_orig is not None:
        sh = [int(d) for d in out.shape]
        out_s = ttnn.slice(out, [0, 0, 0, 0], [sh[0], sh[1], pad_m_orig, sh[3]])
        out.deallocate(True)
        return out_s
    return out


def all_gather_tp(tensor, dim: int = 3, num_links: int = 2, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    out = ttnn.all_gather(
        tensor,
        dim=dim,
        cluster_axis=1,
        num_links=num_links,
        topology=topology,
        memory_config=memory_config,
    )
    tensor.deallocate(False)
    return out


def _dtype_tag(dtype) -> str:
    if dtype == ttnn.bfloat8_b:
        return "BFLOAT8_B"
    if dtype == ttnn.bfloat16:
        return "BFLOAT16"
    if dtype == ttnn.float32:
        return "FLOAT32"
    return str(dtype).split(".")[-1]


def to_weight_tile(
    mesh_device,
    w_2d: Optional[torch.Tensor],
    shard: str = "rep",  # "rep", "col", "row"
    dtype=ttnn.bfloat16,
    transpose: bool = True,
    cache_file_name: Optional[str] = None,
    loader_fn: Optional[Callable[[], torch.Tensor]] = None,
):
    """Upload a 2D weight [out, in] (transposed to [1, 1, in, out] for ttnn.linear) as TILE_LAYOUT DRAM.
    If cache_file_name is set and its .tensorbin already exists, loads directly from disk without calling loader_fn.
    """
    if shard == "col":
        mapper = col_mapper(mesh_device)
    elif shard == "row":
        mapper = row_mapper(mesh_device)
    else:
        mapper = rep_mapper(mesh_device)

    if cache_file_name is not None:
        Path(cache_file_name).parent.mkdir(parents=True, exist_ok=True)
        expected = Path(f"{cache_file_name}_dtype_{_dtype_tag(dtype)}_layout_TILE.tensorbin")
        if expected.exists():
            return ttnn.as_tensor(
                None,
                device=mesh_device,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=mapper,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_file_name=cache_file_name,
            )
        if w_2d is None:
            assert loader_fn is not None
            w_2d = loader_fn()
        t = w_2d.T.contiguous() if transpose else w_2d.contiguous()
        t4 = t.unsqueeze(0).unsqueeze(0)
        return ttnn.as_tensor(
            t4,
            device=mesh_device,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mapper,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            cache_file_name=cache_file_name,
        )

    if w_2d is None:
        assert loader_fn is not None
        w_2d = loader_fn()
    t = w_2d.T.contiguous() if transpose else w_2d.contiguous()
    t4 = t.unsqueeze(0).unsqueeze(0)
    return ttnn.from_torch(
        t4,
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=mapper,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def to_norm_weight_fp32(mesh_device, w_1d: torch.Tensor, shard: str = "rep"):
    """Upload 1D norm weight [D] as [1, 1, 1, D] FP32 TILE_LAYOUT."""
    w4 = w_1d.to(torch.float32).reshape(1, 1, 1, -1)
    mapper = col_mapper(mesh_device) if shard == "col" else rep_mapper(mesh_device)
    return ttnn.from_torch(
        w4,
        device=mesh_device,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=mapper,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


_ONES_COL_CACHE: dict[tuple[int, int, float], object] = {}
_HIFI4_FP32_CFG: Optional[object] = None
_HIFI4_FP32_NO_ACC_CFG: Optional[object] = None


def safe_sum_last_dim_fp32(x, scale: float = 1.0):
    """Exact FP32 sum(x, dim=-1, keepdim=True) * scale without triggering TT-Metal's
    64-bit ttsl::hash program-cache collisions on FillPadDeviceOperation or MatmulDeviceOperation.

    Root causes (upstream TT-Metal):
    1. FillPadDeviceOperation (generic_reductions.cpp:528): ttnn.sum/mean call
       fill_implicit_tile_padding in-place whenever logical_shape[-2] % 32 != 0. Its 3D shape hash
       (ttsl::hash::detail::hash_objects, reflection.hpp:1431) has 14,571 exact 64-bit collisions
       (e.g. [6,11,64]==[6,12,128], [6,43,64]==[6,44,128]), zeroing live rows in-place.
    2. MatmulDeviceOperation (matmul_device_operation.cpp:2115): ttsl::hash collides across
       different batch counts (B, M) with the same D (e.g. (1,6,189,64) == (1,1,513,64) when
       multiplying by [1,1,64,1]). A cache hit runs the 36-tile batched program on a 17-tile output
       buffer, writing 19 tiles past the end of the output tensor and corrupting adjacent DRAM.

    Fix:
    - Always flatten leading batch dims (B0*B1 > 1) to (1, 1, B*M, D) so only a single coordinate
      (height) varies for a given D (hash_combine is strictly bijective on a single coordinate).
    - When height % 32 == 0, fill_implicit_tile_padding is a no-op (fill_pad.cpp:22), so stock
      ttnn.sum/mean is safe. Otherwise compute via HiFi4 FP32 matmul against a cached [1,1,D,1]
      vector of `scale`, which never calls fill_pad and never mutates `x`.
    """
    orig_shape = tuple(int(d) for d in x.shape)
    M = orig_shape[-2]
    D = orig_shape[-1]

    # Q2c: On v0.86.0+ (where FillPad program-hash collision is fixed), prefill shapes (M > 4)
    # call stock ttnn.sum(..., compute_kernel_config=HiFi4/fp32) directly — eliminating
    # safe_reshape_tile and pad/slice overhead (3.9x faster on [1, 6, 4096, 128]).
    # Legacy pinned v0.17.0 keeps the workaround; traced decode (M <= 4) stays on HiFi4 matmul.
    if M > 4 and _supports_oneshot_ar():
        global _HIFI4_FP32_NO_ACC_CFG
        if _HIFI4_FP32_NO_ACC_CFG is None:
            _HIFI4_FP32_NO_ACC_CFG = ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )
        s = ttnn.sum(x, dim=-1, keepdim=True, compute_kernel_config=_HIFI4_FP32_NO_ACC_CFG)
        if scale == 1.0:
            return s
        out = ttnn.mul(s, scale)
        s.deallocate(True)
        return out

    batch_prod = 1
    for d in orig_shape[:-2]:
        batch_prod *= d

    if batch_prod > 1:
        flat_M = batch_prod * M
        if M % 32 == 0 and D % 32 == 0:
            x_flat = ttnn.reshape(x, (1, 1, flat_M, D))
            own_flat = False
        else:
            x_flat = safe_reshape_tile(x, (1, 1, flat_M, D))
            own_flat = True
        out_flat = safe_sum_last_dim_fp32(x_flat, scale=scale)
        if own_flat:
            x_flat.deallocate(True)
        out = safe_reshape_tile(out_flat, (*orig_shape[:-2], M, 1))
        out_flat.deallocate(True)
        return out

    if M % 32 == 0:
        if scale == 1.0:
            return ttnn.sum(x, dim=-1, keepdim=True)
        if abs(scale - (1.0 / D)) < 1e-12:
            return ttnn.mean(x, dim=-1, keepdim=True)
        s = ttnn.sum(x, dim=-1, keepdim=True)
        out = ttnn.mul(s, scale)
        s.deallocate(True)
        return out

    # For prefill unaligned heights (M > 4, M % 32 != 0): pad height to tile multiple M_pad so
    # stock ttnn.sum/mean skips fill_implicit_tile_padding (zero FillPad hash collisions AND
    # exact stock FP32 reduction precision without HiFi4 matmul truncation). Keep M <= 4 on the
    # matmul path so traced decode (M in {1, 2, 4}) stays zero-allocation and bit-identical.
    if M > 4:
        M_pad = ((M + 31) // 32) * 32
        x_pad = ttnn.pad(x, [(0, 0), (0, 0), (0, M_pad - M), (0, 0)], 0.0)
        if scale == 1.0:
            s_pad = ttnn.sum(x_pad, dim=-1, keepdim=True)
        elif abs(scale - (1.0 / D)) < 1e-12:
            s_pad = ttnn.mean(x_pad, dim=-1, keepdim=True)
        else:
            s0 = ttnn.sum(x_pad, dim=-1, keepdim=True)
            s_pad = ttnn.mul(s0, scale)
            s0.deallocate(True)
        x_pad.deallocate(False)
        out = ttnn.slice(s_pad, [0, 0, 0, 0], [1, 1, M, 1])
        s_pad.deallocate(False)
        return out

    global _HIFI4_FP32_CFG
    if _HIFI4_FP32_CFG is None:
        _HIFI4_FP32_CFG = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
    dev = x.device()
    key = (id(dev), D, float(scale))
    col = _ONES_COL_CACHE.get(key)
    if col is None:
        v = torch.full((1, 1, D, 1), float(scale), dtype=torch.float32)
        col = ttnn.from_torch(
            v,
            device=dev,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=rep_mapper(dev),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _ONES_COL_CACHE[key] = col
    return ttnn.matmul(
        x,
        col,
        dtype=ttnn.float32,
        memory_config=x.memory_config(),
        compute_kernel_config=_HIFI4_FP32_CFG,
    )


def safe_reshape_tile(x, shape):
    """Reshape a TILE_LAYOUT tensor via ROW_MAJOR view + tilize, bypassing TT-Metal's
    ReshapeTiledProgramFactory (which leaks/corrupts cached mapping_tensors and calls
    fill_implicit_tile_padding on non-tile-multiple shapes)."""
    rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    r = ttnn.reshape(rm, shape)
    rm.deallocate(False)
    out = ttnn.to_layout(r, ttnn.TILE_LAYOUT)
    r.deallocate(False)
    return out


def exact_rmsnorm(x, weight_fp32, eps: float, out_dtype=ttnn.bfloat16):
    """Exact FP32 RMSNorm using stock ops (collision-safe for all M)."""
    if x.dtype != ttnn.float32:
        x_f = ttnn.typecast(x, ttnn.float32)
        own_x = True
    else:
        x_f = x
        own_x = False
    sq = ttnn.mul(x_f, x_f)
    mean_sq = safe_sum_last_dim_fp32(sq, scale=1.0 / float(x_f.shape[-1]))
    sq.deallocate(True)
    ms_eps = ttnn.add(mean_sq, eps)
    mean_sq.deallocate(True)
    inv_rms = ttnn.rsqrt(ms_eps, fast_and_approximate_mode=False)
    ms_eps.deallocate(True)
    normed = ttnn.mul(x_f, inv_rms)
    if own_x:
        x_f.deallocate(True)
    inv_rms.deallocate(True)
    scaled = ttnn.mul(normed, weight_fp32)
    normed.deallocate(True)
    if out_dtype != ttnn.float32:
        out = ttnn.typecast(scaled, out_dtype)
        scaled.deallocate(True)
        return out
    return scaled


def exact_layernorm(x, weight_fp32, bias_fp32, eps: float, out_dtype=ttnn.float32):
    """Exact FP32 LayerNorm using stock ops (collision-safe for all M)."""
    if x.dtype != ttnn.float32:
        x_f = ttnn.typecast(x, ttnn.float32)
        own_x = True
    else:
        x_f = x
        own_x = False
    inv_d = 1.0 / float(x_f.shape[-1])
    mean = safe_sum_last_dim_fp32(x_f, scale=inv_d)
    centered = ttnn.sub(x_f, mean)
    mean.deallocate(True)
    if own_x:
        x_f.deallocate(True)
    sq = ttnn.mul(centered, centered)
    var = safe_sum_last_dim_fp32(sq, scale=inv_d)
    sq.deallocate(True)
    v_eps = ttnn.add(var, eps)
    var.deallocate(True)
    inv_std = ttnn.rsqrt(v_eps, fast_and_approximate_mode=False)
    v_eps.deallocate(True)
    normed = ttnn.mul(centered, inv_std)
    centered.deallocate(True)
    inv_std.deallocate(True)
    scaled = ttnn.mul(normed, weight_fp32)
    normed.deallocate(True)
    out = ttnn.add(scaled, bias_fp32)
    scaled.deallocate(True)
    if out_dtype != ttnn.float32:
        out_c = ttnn.typecast(out, out_dtype)
        out.deallocate(True)
        return out_c
    return out


def clamped_relu2_tt(x, clamp_scale: float = 16.0, out_dtype=ttnn.bfloat16):
    """Stock-op tanh-clamped squared-ReLU in FP32: relu(16 * tanh(x / 16))^2."""
    if x.shape[2] >= 64 and env_flag("TTMX_FUSED_FFN_ACT"):  # prefill only: decode never has this many rows
        return _clamped_relu2_fused(x, clamp_scale, out_dtype)
    if x.dtype != ttnn.float32:
        x_f = ttnn.typecast(x, ttnn.float32)
        own_x = True
    else:
        x_f = x
        own_x = False
    t1 = ttnn.mul(x_f, 1.0 / clamp_scale)
    if own_x:
        x_f.deallocate(True)
    t2 = ttnn.tanh(t1, fast_and_approximate_mode=False)
    t1.deallocate(True)
    t3 = ttnn.mul(t2, clamp_scale)
    t2.deallocate(True)
    t4 = ttnn.relu(t3)
    t3.deallocate(True)
    t5 = ttnn.square(t4)
    t4.deallocate(True)
    if out_dtype != ttnn.float32:
        out = ttnn.typecast(t5, out_dtype)
        t5.deallocate(True)
        return out
    return t5


def _clamped_relu2_fused(x, clamp_scale: float, out_dtype):
    """The same arithmetic with everything after the first multiply applied before its result is packed."""
    x_f = ttnn.typecast(x, ttnn.float32) if x.dtype != ttnn.float32 else x
    op = ttnn.UnaryOpType
    out = ttnn.mul(
        x_f, 1.0 / clamp_scale, dtype=out_dtype,
        activations=activation(op.TANH, 0.0) + scaled_by(clamp_scale) + activation(op.RELU) + activation(op.SQUARE),
    )
    if x_f is not x:
        x_f.deallocate(True)
    return out


def precompute_read_factors(read_logit: torch.Tensor) -> List[float]:
    return torch.sigmoid(read_logit.float()).tolist()


def precompute_write_factors(write_logit: torch.Tensor, retention_logit: torch.Tensor, max_forget: float = 0.1) -> Tuple[List[float], List[float]]:
    ws = (2.0 * torch.sigmoid(write_logit.float())).tolist()
    rets = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).tolist()
    return ws, rets


def wide_read_tt(streams: List, read_factors: List[float]):
    """Mix 3 FP32 residual streams [1, 1, M, D] -> [1, 1, M, D] FP32."""
    m0 = ttnn.mul(streams[0], read_factors[0])
    m1 = ttnn.mul(streams[1], read_factors[1])
    m2 = ttnn.mul(streams[2], read_factors[2])
    m01 = ttnn.add(m0, m1)
    m0.deallocate(True)
    m1.deallocate(True)
    out = ttnn.add(m01, m2)
    m01.deallocate(True)
    m2.deallocate(True)
    return out


def wide_write_tt(streams: List, update, write_factors: List[float], ret_factors: List[float]) -> List:
    """Update 3 FP32 residual streams in-place (deallocates old streams, returns new list)."""
    if update.dtype != ttnn.float32:
        u_f = ttnn.typecast(update, ttnn.float32)
        own_u = True
    else:
        u_f = update
        own_u = False
    new_streams = []
    for i in range(len(streams)):
        a = ttnn.mul(streams[i], ret_factors[i])
        b = ttnn.mul(u_f, write_factors[i])
        c = ttnn.add(a, b)
        a.deallocate(True)
        b.deallocate(True)
        streams[i].deallocate(True)
        new_streams.append(c)
    if own_u:
        u_f.deallocate(True)
    return new_streams


def activation(op, *params: float) -> List:
    """A one-op activation list for a binary op's operand or result."""
    return [ttnn.UnaryWithParam(op, *params)]


def scaled_by(factor: float) -> List:
    """Operand activation that multiplies by `factor` in FP32, rounded before the binary op reads it."""
    return activation(ttnn.UnaryOpType.MUL_UNARY_SFPU, factor)


def wide_read_fused_tt(streams: List, read_factors: List[float]):
    """`wide_read_tt` in 2 launches instead of 5: the same FP32 products and sums in the same order, but the scaled
    streams stay in L1 instead of going through DRAM (302 MB of DRAM traffic instead of 604 MB at M=4096)."""
    m01 = ttnn.add(
        streams[0], streams[1],
        input_tensor_a_activations=scaled_by(read_factors[0]),
        input_tensor_b_activations=scaled_by(read_factors[1]),
    )
    out = ttnn.add(m01, streams[2], input_tensor_b_activations=scaled_by(read_factors[2]))
    m01.deallocate(True)
    return out


def wide_write_fused_tt(streams: List, update, write_factors: List[float], ret_factors: List[float]) -> List:
    """`wide_write_tt` in 3 launches instead of 9, with the same FP32 rounding steps (453 MB instead of 1,057 MB)."""
    own_u = update.dtype != ttnn.float32  # a BF16 operand would also round its product to BF16
    u_f = ttnn.typecast(update, ttnn.float32) if own_u else update
    new_streams = []
    for s, w, ret in zip(streams, write_factors, ret_factors):
        new_streams.append(ttnn.add(
            s, u_f, input_tensor_a_activations=scaled_by(ret), input_tensor_b_activations=scaled_by(w)
        ))
        s.deallocate(True)
    if own_u:
        u_f.deallocate(True)
    return new_streams


def fused_wide_prefill_mode() -> str:
    """TTMX_FUSED_WIDE_PREFILL: "off" (default), "fused" (1) or "rows" (fused, and rows split over the chips)."""
    raw = os.environ.get("TTMX_FUSED_WIDE_PREFILL", "0").strip().lower()
    if raw == "rows":
        return "rows"
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on"):
        return "fused"
    raise ValueError(f"TTMX_FUSED_WIDE_PREFILL={raw!r}: expected 0, 1 or rows")


# Below this chunk size the gathers and partitions eat what the row split saves. Estimated from the 1-chip op times
# in raw/fused_wide_1chip.json (about even at 512); stage_wide_rows_4chip.py measures it.
ROW_SPLIT_MIN_C = 1024


class PrefillWide:
    """The wide-residual streams of one prefill chunk.

    With `split`, each chip keeps C/n_chips rows of the streams, so reads, norms and writes do 1/n_chips of the work.
    Everything outside this class still sees full [1, 1, C, D] tensors that are equal on all chips: sublayer inputs
    pass through `full_rows`, and `write` takes the sublayer's all-reduced output and keeps this chip's rows.
    Reads and writes are elementwise and `ttnn.rms_norm` works row by row, so the split does not change a bit as long
    as both paths leave the same L1 free: rms_norm switches to a streaming kernel, with other rounding, when its
    buffers do not fit. All tensors here therefore stay in DRAM.
    """

    def __init__(self, mesh_device, C: int, mode: Optional[str] = None):
        mode = fused_wide_prefill_mode() if mode is None else mode
        chips = int(tuple(mesh_device.shape)[1]) if mode == "rows" else 1
        self.split = chips > 1 and C >= ROW_SPLIT_MIN_C and C % (32 * chips) == 0
        self.read = wide_read_tt if mode == "off" else wide_read_fused_tt
        self._write = wide_write_tt if mode == "off" else wide_write_fused_tt

    def start(self, emb_fp32) -> List:
        """The 3 initial streams; consumes `emb_fp32`."""
        first = emb_fp32
        if self.split:
            first = self._own_rows(emb_fp32)
            emb_fp32.deallocate(True)
        return [first, ttnn.clone(first), ttnn.clone(first)]

    def write(self, streams: List, update, write_factors: List[float], ret_factors: List[float]) -> List:
        """Add a full-row sublayer output (still owned by the caller) into the streams."""
        if not self.split:
            return self._write(streams, update, write_factors, ret_factors)
        rows = self._own_rows(update)
        new_streams = self._write(streams, rows, write_factors, ret_factors)
        rows.deallocate(True)
        return new_streams

    def full_rows(self, t):
        """All C rows of a tensor derived from the streams, on every chip; consumes `t`."""
        return all_gather_tp(t, dim=2) if self.split else t

    def call_hook(self, hook: Callable, name: str, stream, rows: int) -> None:
        """Pass a full-row view of `stream` to a debug hook."""
        full = self.full_rows(ttnn.clone(stream)) if self.split else stream
        hook(name, full, rows)
        if self.split:
            full.deallocate(True)

    @staticmethod
    def _own_rows(t):
        return ttnn.mesh_partition(t, 2, 1)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float64).reshape(-1)
    bf = b.to(torch.float64).reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = af.norm() * bf.norm()
    if denom.item() == 0.0:
        return 1.0 if torch.allclose(a.float(), b.float()) else 0.0
    return float((af @ bf / denom).clamp(-1.0, 1.0).item())


def compare_tensors(got: torch.Tensor, ref: torch.Tensor) -> dict:
    g = got.float()
    r = ref.float()
    diff = (g - r).abs()
    g_rms = float(g.pow(2).mean().sqrt().item())
    r_rms = float(r.pow(2).mean().sqrt().item())
    return {
        "pcc": round(pcc(g, r), 7),
        "max_abs": round(float(diff.max().item()), 6),
        "mean_abs": round(float(diff.mean().item()), 6),
        "rms_ratio": round(g_rms / r_rms, 6) if r_rms > 0 else 1.0,
    }


def ttmx_v86_defines() -> list[tuple[str, str]]:
    """Return [("TTMX_TT_METAL_V86", "1")] on tt-metal v0.86.0+ pins, [] on pinned 8c48a109."""
    if hasattr(ttnn, "tools") and hasattr(ttnn.tools, "trace_allocation_tracker"):
        return [("TTMX_TT_METAL_V86", "1")]
    return []
