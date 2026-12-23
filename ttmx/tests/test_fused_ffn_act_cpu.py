#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for the fused FFN activation of chunked prefill (`TTMX_FUSED_FFN_ACT`): same bits, fewer launches."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if "ttnn" not in sys.modules:
    sys.modules["ttnn"] = MagicMock()

import ttmx.blocks.ops as ops  # noqa: E402

TORCH_DTYPE = {"float32": torch.float32, "bfloat16": torch.bfloat16}


class FakeTensor:
    def __init__(self, data: torch.Tensor, dtype: str) -> None:
        self.data, self.dtype, self.shape, self.live = data.to(TORCH_DTYPE[dtype]), dtype, tuple(data.shape), True

    def deallocate(self, force: bool = False) -> None:
        assert self.live, "double deallocate"
        self.live = False


class FakeTTNN:
    float32, bfloat16 = "float32", "bfloat16"
    UnaryOpType = SimpleNamespace(TANH="tanh", MUL_UNARY_SFPU="mul", RELU="relu", SQUARE="square")

    def __init__(self) -> None:
        self.made: list[FakeTensor] = []

    @staticmethod
    def UnaryWithParam(op, *params):
        return op, params

    def _out(self, a, data, dtype=None):
        assert a.live, "op reads a freed tensor"
        self.made.append(FakeTensor(data, dtype or a.dtype))
        return self.made[-1]

    def mul(self, a, scalar, dtype=None, activations=()):
        assert a.dtype == "float32", "the activation needs FP32 input"
        x = a.data * scalar
        for op, params in activations:
            if op == "tanh":
                assert params == (0.0,), "the stock path uses the accurate tanh"
            x = {"tanh": lambda: x.tanh(), "mul": lambda: x * params[0], "relu": lambda: x.relu(),
                 "square": lambda: x * x}[op]()
        return self._out(a, x, dtype)

    def tanh(self, a, fast_and_approximate_mode):
        assert not fast_and_approximate_mode
        return self._out(a, a.data.tanh())

    def relu(self, a):
        return self._out(a, a.data.relu())

    def square(self, a):
        return self._out(a, a.data * a.data)

    def typecast(self, a, dtype):
        return self._out(a, a.data, dtype)


def run(flag: str, rows: int, in_dtype: str, out_dtype: str):
    tt = FakeTTNN()
    x = FakeTensor(torch.randn((1, 1, rows, 256), generator=torch.Generator().manual_seed(0)) * 20, in_dtype)
    with patch.object(ops, "ttnn", tt), patch.dict("os.environ", {"TTMX_FUSED_FFN_ACT": flag}):
        out = ops.clamped_relu2_tt(x, clamp_scale=16.0, out_dtype=out_dtype)
    assert x.live, "the caller owns the input"
    assert [t for t in tt.made if t.live] == [out], "leaked an intermediate"
    assert out.dtype == out_dtype
    return out.data, len(tt.made)


def test_fused_activation_matches():
    for in_dtype in ("float32", "bfloat16"):
        for out_dtype in ("float32", "bfloat16"):
            ref, launches = run("0", 64, in_dtype, out_dtype)
            out, fused = run("1", 64, in_dtype, out_dtype)
            assert ref.abs().max() > 0 and torch.equal(ref, out), (in_dtype, out_dtype)
            assert fused == (1 if in_dtype == "float32" else 2) and launches >= 5
    print("PASS test_fused_activation_matches")


def test_decode_sizes_keep_their_ops():
    for rows in (1, 4, 32):
        assert run("1", rows, "float32", "bfloat16")[1] == run("0", rows, "float32", "bfloat16")[1]
    print("PASS test_decode_sizes_keep_their_ops")


if __name__ == "__main__":
    test_fused_activation_matches()
    test_decode_sizes_keep_their_ops()
    print("ALL PASSED")
