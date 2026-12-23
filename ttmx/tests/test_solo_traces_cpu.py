#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Which traces a lone user's request captures and when, with the real adapter, runner and session on a fake ttnn.

`execute_trace` fails on a trace that is not captured, as on a device.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import List, Tuple
from unittest.mock import patch

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: F401  (installs the ttnn stub)

import torch
import ttnn

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.core.interfaces import SamplingConfig, StepCmd
from ttmx.core.lookup_drafter import DraftDepthPolicy
from ttmx.models.nemochonk import spec_runner
from ttmx.models.nemochonk.adapter import NemoChonkAdapter

DSA = 5
GRAPHS = {
    "_run_m1_graph": "m1", "_run_verify_M_graph": "verify", "_run_mtp_graph": "mtp", "_run_mtp_kv_only_graph": "kv_only",
    "_run_set_mtp_h_m1": "set_h", "_run_set_mtp_h_verify": "set_h", "_run_rollback_graph": "rollback",
}


def make(policy: DraftDepthPolicy = None) -> Tuple[NemoChonkAdapter, List[str]]:
    """A single-slot adapter; the log gets "capture X", "run X" (trace replay) and "write h" (upload of the last h)."""
    log: List[str] = []
    sess = DeviceSession(fabric_config="stub")
    sess.mesh_device = _stub._FakeMD()
    real_capture = sess.capture_trace

    def capture_trace(name, cq_id=0):
        log.append(f"capture {name}")
        return real_capture(name, cq_id)

    sess.capture_trace = capture_trace
    sess.execute_trace = lambda name, cq_id=0, blocking=False: (sess._captured_traces[name], log.append(f"run {name}"))

    r = object.__new__(spec_runner.NemoChonkSpecRunner)
    vars(r).update(
        sess=sess, md=None, rep=None, _am_comp=None, model=None, gdp_ids=[], dsa_ids=[DSA], verify_widths=(2, 4), max_M=4,
        mtp=SimpleNamespace(reset_state=lambda: None), states={DSA: SimpleNamespace(cur_len=0)}, max_seq_len=262144,
        _short_kv_len=2048, _sparse_buckets=[8192, 32768, 65536, 131072], _verify_sparse_buckets=[8192],
        _verify_max_len=33024, _mtp_buckets=[2048, 8192], _mtp_captured_buckets=[], _external_dsa_states=None,
        _last_block_table=None, _pos_h_cache={}, _pos_f_cache={}, _minp_margin=5.5, _mtp_mask_pt=torch.zeros(1, 1, 1, 4),
        _mask_m1_pt=torch.zeros(1, 1, 1, 32), h_norm_m1=SimpleNamespace(dtype=ttnn.bfloat16),
        _deferred_capture=None, _last_h_host=None,
        vbufs={M: dict(pos_f=0, pos_list=[0] * M, pos_B=0, toks=0, minp_out=("minp", M), mask_pt=torch.zeros(1)) for M in (2, 4)},
        **{k: k for k in ("tok_m1", "pos_m1", "pos_f_m1", "mtp_tok", "mtp_pos", "mtp_pos_f", "mtp_h_in", "logits_m1")},
        minp_out_m1=("minp", 1), mtp_am_out=("argmax", 1),
    )
    for name in GRAPHS:
        setattr(r, name, lambda *a, **k: None)
    a = object.__new__(NemoChonkAdapter)
    vars(a).update(
        sess=sess, runner=r, _batched=None, _slot_state={}, _solo_active=False, _default_mtp_policy="fixed_k1",
        _draft_policy=policy or DraftDepthPolicy(), max_seq_len=262144,
    )
    a._device = SimpleNamespace(log=log, h_target=r.h_norm_m1)
    return a, log


def prefill(a: NemoChonkAdapter, n: int, start: int = 0) -> int:
    ids = list(range(100, 100 + n))

    def prefill_chunked(model, toks, states, **kw):
        a._device.log.append("prefill")
        states[DSA].cur_len = n
        return torch.zeros(8), torch.zeros(1, 1, 1, 3072)

    with patch("ttmx.models.nemochonk.prefill.prefill_chunked", prefill_chunked):
        tok, _ = a.prefill_chunk(0, ids[start:], start, (), SamplingConfig(), full_prompt_ids=ids)
    return tok


def decode(a: NemoChonkAdapter, pos: int) -> Tuple[int, ...]:
    cmd = StepCmd(mode="spec", slot_ids=(0,), token_ids=(7,), logical_pos=(pos,), block_tables=((),), sampling=(SamplingConfig(),))
    return a.decode_step(cmd).emitted_tokens[0]


def on_fake_device(test):
    def wrapped():
        def to_torch(t, **kw):
            kind, M = t
            return torch.zeros(4 * M, 256 if kind == "minp" else 16, dtype=torch.int64)

        real_copy = lambda src, dst: _current[0]._device.log.append("write h") if dst is _current[0]._device.h_target else None
        with patch.object(ttnn, "to_torch", to_torch, create=True), \
                patch.object(ttnn, "copy_host_to_device_tensor", real_copy, create=True), \
                patch.object(ttnn, "from_torch", lambda *a, **k: "host", create=True):
            test()
        print(f"PASS {test.__name__}", flush=True)
    wrapped.__wrapped__ = test
    return wrapped


_current: List[NemoChonkAdapter] = []


def fresh(**kw) -> Tuple[NemoChonkAdapter, List[str]]:
    a, log = make(**kw)
    _current[:] = [a]
    return a, log


def captured(log: List[str]) -> List[str]:
    return [x.split(" ", 1)[1] for x in log if x.startswith("capture ")]


@on_fake_device
def test_first_token_comes_before_the_capture() -> None:
    a, log = fresh()
    prefill(a, 64)
    assert log == ["prefill", "write h"], log  # the caller has the first token now
    decode(a, 64)
    first_run = next(i for i, x in enumerate(log) if x.startswith("run "))
    assert captured(log) == captured(log[:first_run]), "a trace was captured in the middle of the first cycle"
    # a captured graph may write h_norm_m1, and the first draft reads it
    last_capture = max(i for i, x in enumerate(log) if x.startswith("capture "))
    assert "write h" in log[last_capture:first_run], log
    n = len(captured(log))
    decode(a, 66)
    assert len(captured(log)) == n and a.last_recapture_ms == 0.0


@on_fake_device
def test_only_the_rollbacks_of_the_captured_widths() -> None:
    for length, widths in ((64, (2,)), (128, (2, 4))):
        a, log = fresh()
        prefill(a, length)
        decode(a, length)
        got = [x for x in captured(log) if x.startswith("rollback")]
        assert got == [f"rollback_{r}" for r in range(max(widths) - 1)], (length, got)
        assert {x for x in captured(log) if x.startswith("verify")} == {f"verify_m{M}_short" for M in widths}


@on_fake_device
def test_unused_capture_is_dropped() -> None:
    a, log = fresh()
    prefill(a, 64)  # ends with its first token
    prefill(a, 200)
    decode(a, 200)
    assert captured(log).count("verify_m2_short") == 1 and a.runner._deferred_capture is None
    prefill(a, 64)
    a.runner.reset_states()
    assert a.runner._deferred_capture is None


@on_fake_device
def test_mutation_capturing_without_restoring_h_is_caught() -> None:
    real = spec_runner.NemoChonkSpecRunner.set_last_h

    def forgets(self, h):
        real(self, h)
        self._last_h_host = None

    with patch.object(spec_runner.NemoChonkSpecRunner, "set_last_h", forgets):
        try:
            test_first_token_comes_before_the_capture.__wrapped__()
        except AssertionError:
            return
    raise AssertionError("mutation not caught")


def main() -> int:
    test_first_token_comes_before_the_capture()
    test_only_the_rollbacks_of_the_captured_widths()
    test_unused_capture_is_dropped()
    test_mutation_capturing_without_restoring_h_is_caught()
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
