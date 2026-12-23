#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for the fused wide-residual read/write of chunked prefill (`TTMX_FUSED_WIDE_PREFILL`).

Runs the 5-op read and 9-op write and their fused versions on a torch-backed `ttnn` stub that rounds like the device
ops (operand activation to FP32, then the add), and requires equal bits, balanced buffers and less DRAM traffic.
"""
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
    def __init__(self, data: torch.Tensor, dtype: str = "float32") -> None:
        self.data, self.dtype, self.live = data.to(TORCH_DTYPE[dtype]), dtype, True

    @property
    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size()

    def deallocate(self, force: bool = False) -> None:
        assert self.live, "double deallocate"
        self.live = False


class FakeTTNN:
    float32, bfloat16 = "float32", "bfloat16"
    UnaryOpType = SimpleNamespace(MUL_UNARY_SFPU="mul")

    def __init__(self) -> None:
        self.made: list[FakeTensor] = []
        self.dram_bytes = 0

    def UnaryWithParam(self, op, value):
        assert op == "mul"
        return value

    def _out(self, inputs, data, dtype):
        assert all(t.live for t in inputs), "op reads a freed tensor"
        out = FakeTensor(data, dtype)
        self.made.append(out)
        self.dram_bytes += sum(t.nbytes for t in inputs) + out.nbytes
        return out

    def mul(self, a, scalar):
        return self._out([a], a.data * scalar, a.dtype)

    def typecast(self, a, dtype):
        return self._out([a], a.data, dtype)

    def add(self, a, b, *, input_tensor_a_activations=(), input_tensor_b_activations=()):
        def activated(t, factors):
            x = t.data
            for f in factors:
                x = x * f  # rounded to the operand's own dtype, as in the device op's intermediate buffer
            return x
        x, y = activated(a, input_tensor_a_activations), activated(b, input_tensor_b_activations)
        return self._out([a, b], x.to(TORCH_DTYPE[a.dtype]) + y, a.dtype)


READ = [0.8131, 0.2718, 0.0931]
WRITE, RETAIN = [1.9137, 0.7123, 0.0117], [0.9531, 0.9017, 0.9999]


def random_inputs(update_dtype: str):
    g = torch.Generator().manual_seed(0)
    shape = (1, 1, 64, 3072)
    streams = [torch.randn(shape, generator=g) * 10.0 ** e for e in (0, 2, -2)]
    return [FakeTensor(s) for s in streams], FakeTensor(torch.randn(shape, generator=g) * 3, update_dtype)


def run(read, write, update_dtype="float32", write_factors=WRITE):
    tt = FakeTTNN()
    streams, update = random_inputs(update_dtype)
    with patch.object(ops, "ttnn", tt):
        new = write(streams, update, write_factors, RETAIN)
        assert not any(s.live for s in streams), "old streams must be freed"
        assert update.live, "the caller owns the update"
        mixed = read(new, READ)
    assert [t for t in tt.made if t.live] == new + [mixed], "leaked an intermediate"
    return [t.data for t in new] + [mixed.data], tt


def same_bits(a, b) -> bool:
    return all(torch.equal(x.view(torch.int32), y.view(torch.int32)) for x, y in zip(a, b))


def test_fused_ops_match_bit_for_bit():
    for update_dtype in ("float32", "bfloat16"):
        ref, ref_tt = run(ops.wide_read_tt, ops.wide_write_tt, update_dtype)
        out, out_tt = run(ops.wide_read_fused_tt, ops.wide_write_fused_tt, update_dtype)
        assert same_bits(ref, out), update_dtype
        assert out_tt.dram_bytes < 0.55 * ref_tt.dram_bytes
    swapped, _ = run(ops.wide_read_fused_tt, ops.wide_write_fused_tt, write_factors=WRITE[::-1])
    assert not same_bits(ref, swapped)
    print("PASS test_fused_ops_match_bit_for_bit")


def test_flag_values():
    with patch.dict("os.environ"):
        ops.os.environ.pop("TTMX_FUSED_WIDE_PREFILL", None)
        assert ops.fused_wide_prefill_mode() == "off"
        for raw, mode in (("0", "off"), ("1", "fused"), ("rows", "rows")):
            ops.os.environ["TTMX_FUSED_WIDE_PREFILL"] = raw
            assert ops.fused_wide_prefill_mode() == mode
        ops.os.environ["TTMX_FUSED_WIDE_PREFILL"] = "row"
        try:
            ops.fused_wide_prefill_mode()
        except ValueError:
            print("PASS test_flag_values")
            return
    raise AssertionError("a misspelled mode must not silently run the default path")


if __name__ == "__main__":
    test_fused_ops_match_bit_for_bit()
    test_flag_values()
    print("ALL PASSED")
