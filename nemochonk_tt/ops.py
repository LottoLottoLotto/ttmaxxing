"""Stock-ttnn-only primitive ops and weight helpers for NemoChonk-Nano-95B on 2x P300c (1x4 Ring).

Rules:
  - 100% stock ttnn ops ONLY (zero custom kernels, zero generic_op, zero overlay).
  - FP32 for wide residual streams, RMSNorm, LayerNorm, GDP state S, and LM head logits.
  - BF16 exact for non-expert linear weights; BFP8_B (100.0% bit-exact from MXFP4) for routed experts.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
import ttnn


def col_mapper(mesh_device):
    return ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(None, -1))


def row_mapper(mesh_device):
    return ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(None, -2))


def rep_mapper(mesh_device):
    return ttnn.ReplicateTensorToMesh(mesh_device)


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


def all_reduce_tp(tensor, num_links: int = 2, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    out = ttnn.all_reduce(
        tensor,
        cluster_axis=1,
        num_links=num_links,
        topology=topology,
        memory_config=memory_config,
    )
    tensor.deallocate(True)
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
    tensor.deallocate(True)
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


def exact_rmsnorm(x, weight_fp32, eps: float, out_dtype=ttnn.bfloat16):
    """Exact FP32 RMSNorm using stock ops (matches glimmer_tt proven pattern)."""
    if x.dtype != ttnn.float32:
        x_f = ttnn.typecast(x, ttnn.float32)
        own_x = True
    else:
        x_f = x
        own_x = False
    sq = ttnn.mul(x_f, x_f)
    mean_sq = ttnn.mean(sq, dim=-1, keepdim=True)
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
    """Exact FP32 LayerNorm using stock ops."""
    if x.dtype != ttnn.float32:
        x_f = ttnn.typecast(x, ttnn.float32)
        own_x = True
    else:
        x_f = x
        own_x = False
    mean = ttnn.mean(x_f, dim=-1, keepdim=True)
    centered = ttnn.sub(x_f, mean)
    mean.deallocate(True)
    if own_x:
        x_f.deallocate(True)
    sq = ttnn.mul(centered, centered)
    var = ttnn.mean(sq, dim=-1, keepdim=True)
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
