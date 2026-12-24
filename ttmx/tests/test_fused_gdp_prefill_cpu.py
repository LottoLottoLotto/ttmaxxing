#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for the fused GDP prefill op list (`TTMX_FUSED_GDP_PREFILL`).

Runs the real `forward_k2_k3_inplace` with both op lists on a torch-backed `ttnn` stub that rounds like the device ops:
operand activations to the operand's dtype, results in FP32 before a BF16 cast. The three custom kernels are replaced by
torch versions that read the same parts of their inputs. Output, recurrent state and conv history must be bit-equal
over several chunks, including padded ones.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if "ttnn" not in sys.modules:
    sys.modules["ttnn"] = MagicMock()
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn  # type: ignore[attr-defined]

import ttmx.blocks.gdp as gdp  # noqa: E402
import ttmx.blocks.gdp_wy_prefill as wy  # noqa: E402
import ttmx.blocks.ops as ops  # noqa: E402
import ttmx.kernels.gdp_conv_split as conv_split  # noqa: E402
import ttmx.kernels.wy_scan as wy_scan  # noqa: E402
import ttmx.kernels.wy_tinv as wy_tinv  # noqa: E402

H, DK, DV, NH, DIM = 6, 128, 64, 3, 64
TORCH_DTYPE = {"float32": torch.float32, "bfloat16": torch.bfloat16}


class FakeTensor:
    def __init__(self, data: torch.Tensor, dtype: str, buffer=None) -> None:
        self.data, self.dtype, self.layout = data.to(TORCH_DTYPE[dtype]), dtype, "tile"
        self.buffer = buffer or SimpleNamespace(live=True)

    @property
    def shape(self):
        return tuple(self.data.shape)

    @property
    def tile_bytes(self) -> int:
        *batch, h, w = self.shape
        n = -(-h // 32) * -(-w // 32) * 1024 * self.data.element_size()
        for b in batch:
            n *= b
        return n

    def device(self):
        return "device"

    def deallocate(self, force: bool = False) -> None:
        if force:
            self.buffer.live = False


def exp(x: torch.Tensor, fast: bool) -> torch.Tensor:
    return torch.exp(x) * (1.0 + 2.0 ** -9) if fast else torch.exp(x)  # the two modes must stay distinguishable


class FakeTTNN:
    float32, bfloat16 = "float32", "bfloat16"
    TILE_LAYOUT, ROW_MAJOR_LAYOUT, DRAM_MEMORY_CONFIG, L1_MEMORY_CONFIG = "tile", "rm", "dram", "l1"
    UnaryOpType = SimpleNamespace(EXP="exp", CLAMP_TSS="clamp", MUL_UNARY_SFPU="mul", SILU="silu", SOFTPLUS="softplus")

    def __init__(self) -> None:
        self.launches, self.dram_bytes = 0, 0
        self.experimental = SimpleNamespace(
            nlp_create_qkv_heads=self._create_heads, nlp_concat_heads=self._concat_heads
        )

    def _launch(self, inputs, data, dtype) -> FakeTensor:
        assert all(t.buffer.live for t in inputs), "op reads a freed tensor"
        out = FakeTensor(data, dtype)
        self.launches += 1
        self.dram_bytes += sum(t.tile_bytes for t in inputs) + out.tile_bytes
        return out

    @staticmethod
    def UnaryWithParam(op, *params):
        return op, params

    @staticmethod
    def _apply(x: torch.Tensor, chain) -> torch.Tensor:
        fns = {"mul": lambda f: x * f, "clamp": x.clamp, "exp": lambda fast: exp(x, bool(fast)), "silu": lambda: F.silu(x),
               "softplus": lambda beta, threshold: F.softplus(x, beta, threshold)}
        for op, params in chain:
            x = fns[op](*params)
        return x

    def _binary(self, fn, a, b, activations=(), input_tensor_a_activations=(), input_tensor_b_activations=(),
                dtype=None):
        inputs = [a] + ([b] if isinstance(b, FakeTensor) else [])
        assert all(t.dtype == "float32" for t in inputs)
        x = self._apply(a.data, input_tensor_a_activations)
        y = self._apply(b.data, input_tensor_b_activations) if isinstance(b, FakeTensor) else b
        return self._launch(inputs, self._apply(fn(x, y), activations), dtype or a.dtype)

    def mul(self, a, b, **k):
        return self._binary(lambda x, y: x * y, a, b, **k)

    multiply = mul

    def add(self, a, b, **k):
        return self._binary(lambda x, y: x + y, a, b, **k)

    def subtract(self, a, b, **k):
        return self._binary(lambda x, y: x - y, a, b, **k)

    def _unary(self, fn, a):
        return self._launch([a], fn(a.data), a.dtype)

    def exp(self, a, fast_and_approximate_mode=False):
        return self._unary(lambda x: exp(x, fast_and_approximate_mode), a)

    def clamp(self, a, max):
        return self._unary(lambda x: x.clamp(max=max), a)

    def silu(self, a):
        return self._unary(F.silu, a)

    def softplus(self, a):
        return self._unary(F.softplus, a)

    def sigmoid(self, a):
        return self._unary(torch.sigmoid, a)

    def rms_norm(self, a, *, epsilon, compute_kernel_config):
        return self._unary(lambda x: x * torch.rsqrt((x * x).mean(-1, keepdim=True) + epsilon), a)

    def typecast(self, a, dtype):
        return self._launch([a], a.data, dtype)

    def matmul(self, a, b, *, dtype, compute_kernel_config, program_config=None, memory_config=None):
        return self._launch([a, b], a.data.float() @ b.data.float(), dtype)

    linear = matmul

    def slice(self, a, start, end):
        return self._launch([a], a.data[tuple(slice(s, e) for s, e in zip(start, end))].clone(), a.dtype)

    def concat(self, tensors, dim):
        return self._launch(tensors, torch.cat([t.data for t in tensors], dim=dim), tensors[0].dtype)

    def repeat(self, a, reps):
        return self._launch([a], a.data.repeat(*reps), a.dtype)

    def transpose(self, a, d0, d1):
        return self._launch([a], a.data.transpose(d0, d1).contiguous(), a.dtype)

    def permute(self, a, dims):
        return self._launch([a], a.data.permute(dims).contiguous(), a.dtype)

    def to_layout(self, a, layout):
        return self._launch([a], a.data.clone(), a.dtype)

    def reshape(self, a, shape):
        assert a.buffer.live
        return FakeTensor(a.data.reshape(shape), a.dtype, a.buffer)

    def copy(self, src, dst):
        assert src.buffer.live and dst.buffer.live
        dst.data.copy_(src.data)

    def zeros(self, shape, *, dtype, layout, device):
        return FakeTensor(torch.zeros(shape), dtype)

    empty = zeros

    def from_torch(self, data, *, device, dtype, layout, mesh_mapper=None):
        return FakeTensor(data.clone(), dtype)

    def ReplicateTensorToMesh(self, device):
        return "replicate"

    def _create_heads(self, a, *, num_heads, num_kv_heads, transpose_k_heads):
        assert num_kv_heads == 0 and not transpose_k_heads and a.shape[3] // num_heads % 32 == 0
        b, _, s, w = a.shape
        return self._launch([a], a.data.reshape(b, s, num_heads, w // num_heads).transpose(1, 2), a.dtype), None, None

    def _concat_heads(self, a):
        b, h, s, d = a.shape
        return self._launch([a], a.data.transpose(1, 2).reshape(b, 1, s, h * d), a.dtype)


def fake_conv_split(qkvg, prev, conv_w, q_out, k_out, v_out, *, M):
    """A causal 2-tap filter + SiLU in place of the 4-tap one: enough to depend on the previous chunk."""
    x = torch.cat([prev.data[..., 31:32, :], qkvg.data[..., :4224]], dim=2).float()[0, 0]
    y = F.silu(x[1:] + 0.5 * x[:-1])
    q, k, v = y.split([H * DK, H * NH * DK, H * NH * DV], dim=1)
    q_out.data = q.reshape(M, H, DK).transpose(0, 1)[None].contiguous()
    k_out.data = k.reshape(M, H, NH, DK).transpose(0, 1).reshape(1, H, M * NH, DK)
    v_out.data = v.reshape(M, H, NH, DV).transpose(0, 1).reshape(1, H, M * NH, DV)


def fake_tinv(N, T_out, *, H_local, nb, L):
    """(I + N)^-1 from the strictly lower part of N only, like nemochonk_wy_tinv.cpp."""
    eye = torch.eye(L).expand(H_local, nb, L, L)
    T_out.data = torch.linalg.solve_triangular(eye + N.data.tril(-1), eye, upper=False, unitriangular=True)


def fake_scan(U, W, q_decay, intra, k_dec_t, g_last_exp, S_in, O_out, S_out, *, H_local, nb, B, L):
    if W is None:  # one tensor [U | W]
        assert U.shape[3] == DV + DK and U.buffer.live
        U, W = FakeTensor(U.data[..., :DV], U.dtype), FakeTensor(U.data[..., DV:], U.dtype)
    for t in (U, W, q_decay, intra, k_dec_t, g_last_exp, S_in):
        assert t.buffer.live and t.dtype == "float32"
    S, out = S_in.data[0], []
    for b in range(nb):
        v_new = U.data[:, b] - W.data[:, b] @ S
        out.append(q_decay.data[:, b] @ S + intra.data[:, b] @ v_new)
        S = S * g_last_exp.data[:, b] + k_dec_t.data[:, b] @ v_new
    O_out.data, S_out.data = torch.stack(out, dim=1), S[None]


def make_layer(tt: FakeTTNN):
    g = torch.Generator().manual_seed(0)

    def weight(*shape, dtype="float32", scale=1.0):
        return FakeTensor(torch.randn(shape, generator=g) * scale, dtype)

    layer = object.__new__(gdp.GDPLayerTT)
    layer.__dict__.update(
        H=H, Dk=DK, Dv=DV, Nh=NH, md="device", idx=0, q_scale=DK ** -0.5, norm_eps=1e-5,
        cfgs={"hifi4_fp32": 4, "hifi2_fp32": 2},
        wqkvg=weight(1, 1, DIM, 4608, dtype="bfloat16", scale=0.2), w_db=weight(1, 1, DIM, 64, dtype="bfloat16", scale=0.2),
        wo=weight(1, 1, H * DV, DIM, dtype="bfloat16"), qkv_conv_4=[weight(1, 1, 1, 4224, dtype="bfloat16")] * 4,
        conv_w_k2=None, _conv32_dummy=(None, None, None), dt_bias=weight(1, H, 1, 1),
        neg_exp_A=FakeTensor(-torch.rand((1, H, 1, 1), generator=g) * 0.1, "float32"), o_norm_w=weight(1, H, 1, DV),
        get_k2_conv=lambda *a, **k: SimpleNamespace(run=lambda *a: None),
    )
    return layer


def fake_copy(src: FakeTensor, dst: FakeTensor, *, rows: int, src_row: int = 0, dst_row: int = 0) -> None:
    assert src.buffer.live and src.dtype == dst.dtype and not (rows | src_row | dst_row) % 32
    dst.data[:, :, dst_row : dst_row + rows] = src.data[:, :, src_row : src_row + rows, : dst.shape[-1]]


@contextlib.contextmanager
def on_stub(tt: FakeTTNN, fused: bool = True):
    """Run the layer's real code on `tt`."""
    wy._CONST_CACHE.clear()
    with patch.object(ops, "ttnn", tt), patch.object(gdp, "ttnn", tt), patch.object(wy, "ttnn", tt), \
            patch.object(gdp, "all_reduce_tp", lambda t, **k: t), \
            patch.object(conv_split, "run_gdp_conv_silu_split", fake_conv_split), \
            patch.object(gdp, "copy_rows_of_tiles", fake_copy), \
            patch.object(wy_tinv, "run_wy_tinv_fused", fake_tinv), \
            patch.object(wy_scan, "run_wy_scan_fused", fake_scan), \
            patch.dict("os.environ", {"TTMX_FUSED_GDP_PREFILL": "1" if fused else "0"}):
        yield
    wy._CONST_CACHE.clear()


def run(fused: bool, chunks):
    """Run chunks of (C, valid rows) through one layer; return every output and state, and the stub."""
    tt = FakeTTNN()
    state = SimpleNamespace(pos=0, conv_tail3_rm=None, conv_packed=None, S=FakeTensor(torch.zeros(1, H, DK, DV), "float32"))
    g = torch.Generator().manual_seed(1)
    seen = []
    with on_stub(tt, fused):
        layer = make_layer(tt)
        for C, valid in chunks:
            x = FakeTensor(torch.randn((1, 1, C, DIM), generator=g), "bfloat16")
            out = layer.forward_k2_k3_inplace(x, state, C, {}, valid_len=valid)
            seen += [(f"out {C}/{valid}", out.data[:, :, :valid].clone()), (f"S {C}/{valid}", state.S.data.clone()),
                     (f"conv tail {C}/{valid}", state.conv_tail3_rm.data.clone())]
    return seen, tt


def assert_same(ref, out) -> None:
    for (name, a), (_, b) in zip(ref, out, strict=True):
        assert a.isfinite().all() and a.abs().max() > 0, name
        assert a.dtype == b.dtype and torch.equal(a, b), f"{name} differs"


CASES = (
    ((64, 64), (64, 64), (64, 50)),  # B = 32, state carried over twice, padded tail
    ((512, 512), (128, 100)),        # B = 64, then B = 32
    ((512, 300),),                   # padded rows beyond a whole block
)


def test_fused_list_is_bit_equal_and_cheaper():
    for chunks in CASES:
        ref, ref_tt = run(False, chunks)
        out, out_tt = run(True, chunks)
        assert_same(ref, out)
        assert out_tt.launches < ref_tt.launches and out_tt.dram_bytes < 0.8 * ref_tt.dram_bytes
    print(f"PASS test_fused_list_is_bit_equal_and_cheaper ({ref_tt.launches} -> {out_tt.launches} launches)")


def test_conv_history_is_the_last_three_rows():
    """With the masks that `prefill_chunked` builds once for all layers, for every number of rows in the last chunk. The rows
    before a chunk count as well: after one or two tokens the history reaches into the chunk before."""
    tt = FakeTTNN()
    with on_stub(tt):
        layer, g = make_layer(tt), torch.Generator().manual_seed(2)
        for C, lengths in ((64, range(1, 65)), (128, (65, 66, 67, 95, 96, 97, 127, 128)), (256, (129, 130, 160, 255))):
            for valid in lengths:
                for before in (0, 64):
                    state = SimpleNamespace(pos=0, conv_tail3_rm=None, conv_packed=None, S=FakeTensor(torch.zeros(1, H, DK, DV), "float32"))
                    rows = [torch.zeros(3, 4224, dtype=torch.bfloat16)]
                    for size, n in ((before, before), (C, valid)):
                        if n:
                            x = FakeTensor(torch.randn((1, 1, size, DIM), generator=g), "bfloat16")
                            masks = gdp.build_gdp_valid_masks("device", size, n)
                            layer.forward_k2_k3_inplace(x, state, size, {}, valid_len=n, valid_masks=masks)
                            rows.append(tt.linear(x, layer.wqkvg, dtype="bfloat16", compute_kernel_config=None).data[0, 0, :n, :4224])
                    want, got = torch.cat(rows)[-3:], state.conv_tail3_rm.data[0, 0, -3:]
                    assert torch.equal(want, got), f"{valid} rows of {C}, after {before}"
    print("PASS test_conv_history_is_the_last_three_rows")


def test_wrong_exp_mode_is_caught():
    real = wy.activation

    def swapped(op, *params):
        return real(op, 1.0 - params[0]) if op == "exp" else real(op, *params)

    ref, _ = run(False, CASES[0])
    with patch.object(wy, "activation", swapped):
        out, _ = run(True, CASES[0])
    try:
        assert_same(ref, out)
    except AssertionError:
        print("PASS test_wrong_exp_mode_is_caught")
        return
    raise AssertionError("swapped exp modes went unnoticed")


if __name__ == "__main__":
    test_fused_list_is_bit_equal_and_cheaper()
    test_conv_history_is_the_last_three_rows()
    test_wrong_exp_mode_is_caught()
    print("ALL PASSED")
