#!/usr/bin/env python3
"""CPU regression + mutation test for the dangling-solo-trace bug on master e4731c8.

Sequence reproduced:
  1. Lone solo request finishes -> reset_slot(0) sets _solo_active = False while leaving
     solo traces ('decode_m1', 'verify_m2', ...) in sess._captured_traces.
  2. Batched short prompt (< 17 tok) enters prefill_chunk -> ensure_trace(B) compiles
     batched programs while solo traces are still live -> MUST release solo traces first,
     otherwise DeviceSession._check_prog_cache_guard raises HARD GUARD!
"""
from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

# Stub ttnn on CPU-only host
if "ttnn" not in sys.modules:
    _m = types.ModuleType("ttnn")
    _m.FabricConfig = types.SimpleNamespace(FABRIC_1D_RING="ring")
    _m.Topology = types.SimpleNamespace(Ring="Ring")
    _m.bfloat16 = "bfloat16"
    _m.float32 = "float32"
    _m.bfloat8_b = "bfloat8_b"
    _m.uint32 = "uint32"
    _m.int32 = "int32"
    _m.TILE_LAYOUT = "TILE"
    _m.ROW_MAJOR_LAYOUT = "RM"
    _m.DRAM_MEMORY_CONFIG = "DRAM"
    _m.L1_MEMORY_CONFIG = "L1"
    _m.Tensor = object
    _m.MeshDevice = object
    _m.begin_trace_capture = lambda dev, cq_id=0: 101
    _m.end_trace_capture = lambda dev, tid, cq_id=0: None
    _m.release_trace = lambda dev, tid: None
    _m.synchronize_device = lambda dev: None
    def _ttnn_getattr(name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return MagicMock()
    _m.__getattr__ = _ttnn_getattr
    sys.modules["ttnn"] = _m

import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn  # type: ignore[attr-defined]

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.core.interfaces import SamplingConfig, StepCmd
from ttmx.models.nemochonk.adapter import NemoChonkAdapter


class _FakeMD:
    def __init__(self) -> None:
        self.entries = 1000

    def num_program_cache_entries(self) -> int:
        return self.entries


def _make_adapter_after_lone_finish():
    ad = object.__new__(NemoChonkAdapter)
    sess = DeviceSession(fabric_config="stub")
    md = _FakeMD()
    sess.mesh_device = md
    # Simulate solo traces left live after lone request finished & reset_slot(0) cleared _solo_active
    sess._captured_traces = {"decode_m1": 1, "verify_m2": 2, "mtp_step": 3}
    sess._trace_prog_cache_baseline = 1000
    ad.sess = sess
    ad._solo_active = False
    ad.runner = MagicMock()
    ad._slot_prefill_states = {}
    ad._slot_extra_live = {}
    ad._slot_state = {}

    batched = MagicMock()
    batched.batch_buckets = (2, 4, 8)
    batched._trace_names = {}

    def _ensure_trace(B: int, kv_lim: int = 2048) -> float:
        # Compiling a new batched trace increments program cache!
        md.entries += 12
        with sess.capture_trace(f"m3a_batched_B{B}_K{kv_lim}"):
            pass
        batched._trace_names[(B, kv_lim)] = f"m3a_batched_B{B}_K{kv_lim}"
        return 0.01

    def _step_batched(B, sids, tids, poss, **kw):
        if (B, 2048) not in batched._trace_names:
            _ensure_trace(B, 2048)
        return [42] * B, None

    batched.ensure_trace.side_effect = _ensure_trace
    batched.step_batched.side_effect = _step_batched
    ad._batched = batched
    return ad, sess, md


def test_batched_short_prefill_after_lone_finish_succeeds() -> None:
    ad, sess, _md = _make_adapter_after_lone_finish()
    tok, info = ad.prefill_chunk(
        slot=0,
        token_ids=[10, 11, 12],
        start_pos=0,
        block_table=[1],
        sampling=SamplingConfig(temperature=0.0),
        is_final=True,
        full_prompt_ids=[10, 11, 12],
    )
    assert tok == 42
    assert info["prefill_path"] == "batched_traced"
    assert "decode_m1" not in sess._captured_traces
    assert "m3a_batched_B2_K2048" in sess._captured_traces


def test_batched_decode_after_lone_finish_succeeds() -> None:
    ad, sess, _md = _make_adapter_after_lone_finish()
    cmd = StepCmd(
        slot_ids=(0, 1),
        token_ids=(10, 20),
        logical_pos=(5, 5),
        block_tables=((1,), (2,)),
        sampling=(SamplingConfig(temperature=0.0), SamplingConfig(temperature=0.0)),
        mode="plain",
    )
    res = ad.decode_step(cmd)
    assert res.emitted_tokens == ((42,), (42,))
    assert "decode_m1" not in sess._captured_traces
    assert "m3a_batched_B2_K2048" in sess._captured_traces


def test_mutation_without_fix_raises_hard_guard() -> None:
    orig = NemoChonkAdapter._release_dangling_solo_traces
    try:
        NemoChonkAdapter._release_dangling_solo_traces = lambda self: None  # type: ignore[assignment]
        for label, fn in (
            ("prefill_chunk", test_batched_short_prefill_after_lone_finish_succeeds),
            ("decode_step", test_batched_decode_after_lone_finish_succeeds),
        ):
            raised = False
            try:
                fn()
            except RuntimeError as e:
                raised = "HARD GUARD" in str(e) and "decode_m1" in str(e)
            assert raised, f"Mutation NOT caught for {label}!"
    finally:
        NemoChonkAdapter._release_dangling_solo_traces = orig
    print("  [mutation] disabling _release_dangling_solo_traces CAUGHT on both prefill_chunk and decode_step", flush=True)


def main() -> int:
    test_batched_short_prefill_after_lone_finish_succeeds()
    test_batched_decode_after_lone_finish_succeeds()
    test_mutation_without_fix_raises_hard_guard()
    print("DANGLING SOLO TRACE FIX CPU TESTS + MUTATION PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
