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
GRAPHS = (
    "_run_m1_graph", "_run_verify_M_graph", "_run_mtp_graph", "_run_mtp_kv_only_graph", "_run_set_mtp_h_m1",
    "_run_set_mtp_h_verify", "_run_rollback_graph",
)


def make(slots: int = 1) -> Tuple[NemoChonkAdapter, List[str]]:
    """An adapter with one slot, or with several and the persistent traces captured as at server start. The log gets "capture X", "run X" (trace replay) and "write h" (upload of the last h)."""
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
        _verify_max_len=33024, _mtp_buckets=[2048, 8192], _external_dsa_states=None,
        _last_block_table=None, _highest_block=[], coupled_drafts=False, use_fused_append=True, _pos_h_cache={}, _pos_f_cache={}, _minp_margin=5.5, _mtp_mask_pt=torch.zeros(1, 1, 1, 4),
        _mask_m1_pt=torch.zeros(1, 1, 1, 32), h_norm_m1=SimpleNamespace(dtype=ttnn.bfloat16),
        _deferred_capture=None, _last_h_host=None, persistent=frozenset(), _num_kv_blocks=4096, _pt_m1=None,
        vbufs={M: dict(pos_f=0, pos_list=[0] * M, pos_B=0, toks=0, minp_out=("minp", M), mask_pt=torch.zeros(1),
                       pt_row=0, pt_B=0) for M in (2, 4)},
        **{k: k for k in ("tok_m1", "pos_m1", "pos_f_m1", "mtp_tok", "mtp_pos", "mtp_pos_f", "mtp_h_in", "logits_m1")},
        minp_out_m1=("minp", 1), mtp_am_out=("argmax", 1),
    )
    for name in GRAPHS:
        setattr(r, name, lambda *a, **k: None)
    a = object.__new__(NemoChonkAdapter)
    vars(a).update(
        sess=sess, runner=r, _batched=None, _slot_state={}, _solo_active=False, _default_mtp_policy="fixed_k1",
        _draft_policy=DraftDepthPolicy(), max_seq_len=262144,
    )
    a._device = SimpleNamespace(log=log, h_target=r.h_norm_m1)
    if slots > 1:
        pool = SimpleNamespace(shape=(6129, 1, 64, 256))
        r._external_dsa_states = r.states
        r.states[DSA].k_cache_paged, r.states[DSA].block_size = pool, 64
        with patch.object(ttnn, "copy_host_to_device_tensor", lambda *x: None, create=True):
            r.set_block_table(range(1, 33))
            traces = r.persistent_traces()
            for name, graph in [("m3a_batched_B2_K2048", lambda: None), *traces]:
                with sess.capture_trace(name):
                    graph()
        r.persistent = frozenset(name for name, _ in traces)
        a._batched = SimpleNamespace(
            _trace_names={(2, 2048): "m3a_batched_B2_K2048"}, live_trace_names=lambda: ["m3a_batched_B2_K2048"], drafts=None, _trace_arena=None, load_slot_from_states=lambda *x, **k: None,
        )
        log.clear()
    return a, log


def blocks(n: int, first: int) -> Tuple[int, ...]:
    return tuple(range(first, first + (n + 64) // 64 + 1))


def prefill(a: NemoChonkAdapter, n: int, start: int = 0, first_block: int = 1) -> int:
    ids = list(range(100, 100 + n))

    def prefill_chunked(model, toks, states, **kw):
        a._device.log.append("prefill")
        states[DSA].cur_len = n
        return torch.zeros(8), torch.zeros(1, 1, 1, 3072)

    with patch("ttmx.models.nemochonk.prefill.prefill_chunked", prefill_chunked):
        tok, _ = a.prefill_chunk(
            0, ids[start:], start, blocks(n, first_block) if a._batched else (), SamplingConfig(), full_prompt_ids=ids,
            use_solo_spec=a._batched is not None,
        )
    return tok


def decode(a: NemoChonkAdapter, pos: int, first_block: int = 1) -> Tuple[int, ...]:
    cmd = StepCmd(mode="spec", slot_ids=(0,), token_ids=(7,), logical_pos=(pos,),
                  block_tables=(blocks(pos, first_block) if a._batched else (),), sampling=(SamplingConfig(),))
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


@on_fake_device
def test_short_requests_use_the_persistent_traces() -> None:
    a, log = fresh(slots=8)
    persistent = set(a.sess._captured_traces)
    for n in (2, 5, 16, 17, 64, 100, 128, 1000, 1900):
        prefill(a, n)
        for i in range(3):
            decode(a, n + i)
        a.runner.reset_states()
        a._solo_active = False
        assert not captured(log), (n, captured(log))
    assert set(a.sess._captured_traces) == persistent
    assert a.last_recapture_ms == 0.0


@on_fake_device
def test_what_the_persistent_traces_do_not_cover() -> None:
    a, log = fresh(slots=8)
    persistent = set(a.sess._captured_traces)
    # a longer prompt captures its own tier, but no trace that is live already
    prefill(a, 3000)
    decode(a, 3000)
    assert captured(log) == ["verify_m2_b8192", "verify_m4_b8192", "mtp_step_b8192"], captured(log)
    # a request that starts elsewhere in the pool must not replay a trace with the home blocks' address
    a._solo_active = False
    log.clear()
    prefill(a, 64, first_block=40)
    decode(a, 64, first_block=40)
    assert captured(log) == ["verify_m2_short_gather"], captured(log)
    assert "run verify_m2_short_gather" in log and "run verify_m2_short" not in log
    # crossing 2,048 tokens in the middle of an answer
    a._solo_active = False
    log.clear()
    prefill(a, 1900)
    for pos in (1900, 2040, 2047, 2060):
        decode(a, pos)
    assert "run verify_m2_short" in log and "run verify_m2_b8192" in log
    # several users: the on-demand traces go, the persistent ones stay
    a.demote_solo_spec_to_batched()
    assert set(a.sess._captured_traces) == persistent


@on_fake_device
def test_single_slot_short_prompts_and_prefix_reuse() -> None:
    """These raised: KeyError for a prompt of 2..16 tokens, HARD GUARD after a longer one, KeyError on a reused prefix."""
    a, log = fresh()
    for n in (2, 5, 16):
        prefill(a, n)
        decode(a, n)
    prefill(a, 64)
    decode(a, 64)
    prefill(a, 5)
    decode(a, 5)
    a.runner.step_mtp_kv_only(7, 63)
    assert log[-1] == "run mtp_kv_only"


@on_fake_device
def test_trace_plan() -> None:
    a, _ = fresh()
    r = a.runner

    def names(cur_end, need_short, **kw):
        return [n for n, _ in r._trace_plan(cur_end=cur_end, need_short=need_short, **kw)]

    spec = ["set_mtp_h_v2_0", "set_mtp_h_v2_1", "set_mtp_h_v4_0", "set_mtp_h_v4_1", "set_mtp_h_v4_2", "set_mtp_h_v4_3",
            "rollback_0", "rollback_1", "rollback_2"]
    assert names(100, True) == ["verify_m2_short", "verify_m4_short", "mtp_step_b2048", *spec]
    assert names(3000, False) == ["verify_m2_b8192", "verify_m4_b8192", "mtp_step_b8192", *spec]
    assert names(9000, False) == ["verify_m2", "verify_m4", "mtp_step", *spec]
    assert names(20000, False) == ["decode_m1_b32768", "verify_m2", "verify_m4", "mtp_step", *spec]
    assert names(40000, False, capture_spec=False) == ["decode_m1_b65536"]
    assert names(200000, False, capture_spec=False) == ["decode_m1"]
    assert names(10, True, capture_spec=False) == ["decode_m1_short"]


def main() -> int:
    test_short_requests_use_the_persistent_traces()
    test_what_the_persistent_traces_do_not_cover()
    test_single_slot_short_prompts_and_prefix_reuse()
    test_trace_plan()
    test_first_token_comes_before_the_capture()
    test_only_the_rollbacks_of_the_captured_widths()
    test_unused_capture_is_dropped()
    test_mutation_capturing_without_restoring_h_is_caught()
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
