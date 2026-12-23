#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""A lone prompt of any length, and a reused prefix, only replay traces that are captured.

Runs the real adapter, runner and session on a fake ttnn; `execute_trace` fails on a missing trace as on a device.
Prompts of 2..16 tokens and reused prefixes failed that way with drafts on: "KeyError: 'set_mtp_h_m1'".
"""
from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Callable, List, Tuple
from unittest.mock import patch

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: F401  (installs the ttnn stub)

import torch
import ttnn

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.core.interfaces import SamplingConfig, StateSnapshot, StepCmd
from ttmx.core.lookup_drafter import DraftDepthPolicy
from ttmx.models.nemochonk.adapter import NemoChonkAdapter, _NemoPrefixPayload
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner

DSA = 5
GRAPHS = (
    "_run_m1_graph", "_run_verify_M_graph", "_run_mtp_graph", "_run_mtp_kv_only_graph", "_run_set_mtp_h_m1",
    "_run_set_mtp_h_verify", "_run_rollback_graph",
)


def make_adapter() -> Tuple[NemoChonkAdapter, List[str]]:
    """A single-slot adapter without live traces, and the log of the traces it replays."""
    log: List[str] = []
    sess = DeviceSession(fabric_config="stub")
    sess.mesh_device = _stub._FakeMD()
    sess.execute_trace = lambda name, cq_id=0, blocking=False: (sess._captured_traces[name], log.append(name))
    r = object.__new__(NemoChonkSpecRunner)
    vars(r).update(
        sess=sess, md=None, rep=None, _am_comp=None, model=None, gdp_ids=[], dsa_ids=[DSA], verify_widths=(2, 4), max_M=4,
        mtp=SimpleNamespace(reset_state=lambda: None), states={DSA: SimpleNamespace(cur_len=0)}, max_seq_len=33024,
        _short_kv_len=2048, _sparse_buckets=[8192, 32768], _verify_sparse_buckets=[8192], _verify_max_len=33024,
        _mtp_buckets=[2048, 8192], _external_dsa_states=None, _last_block_table=None, _highest_block=[],
        _pos_h_cache={}, _pos_f_cache={}, _minp_margin=5.5, _deferred_capture=None, _last_h_host=None,
        persistent=frozenset(), coupled_drafts=False, _mtp_mask_pt=torch.zeros(1, 1, 1, 4096),
        _mask_m1_pt=torch.zeros(1, 1, 1, 32), h_norm_m1=SimpleNamespace(dtype=ttnn.bfloat16),
        vbufs={M: dict(pos_f=0, pos_list=[0] * M, pos_B=0, toks=0, minp_out=("minp", M)) for M in (2, 4)},
        **{k: k for k in ("tok_m1", "pos_m1", "pos_f_m1", "mtp_tok", "mtp_pos", "mtp_pos_f", "mtp_h_in", "logits_m1")},
        minp_out_m1=("minp", 1), mtp_am_out=("argmax", 1),
    )
    for name in GRAPHS:
        setattr(r, name, lambda *a, **k: None)
    a = object.__new__(NemoChonkAdapter)
    vars(a).update(
        sess=sess, runner=r, _batched=None, _slot_state={}, _solo_active=False, _default_mtp_policy="fixed_k1",
        _draft_policy=DraftDepthPolicy(), max_seq_len=33024,
    )
    return a, log


def ask(a: NemoChonkAdapter, n: int, spec_k: int = -1, start: int = 0) -> None:
    """Prefill tokens start..n of a prompt and decode three steps."""
    ids, sampling = list(range(100, 100 + n)), SamplingConfig(spec_k=spec_k)

    def prefill_chunked(model, toks, states, **kw):
        states[DSA].cur_len = n
        return torch.zeros(8), torch.zeros(1, 1, 1, 3072)

    with patch("ttmx.models.nemochonk.prefill.prefill_chunked", prefill_chunked):
        a.prefill_chunk(0, ids[start:], start, (), sampling, full_prompt_ids=ids)
    for i in range(3):
        a.decode_step(StepCmd(
            mode="plain" if spec_k == 0 else "spec", slot_ids=(0,), token_ids=(7,), logical_pos=(n + i,),
            block_tables=((),), sampling=(sampling,),
        ))


def fake_device(test: Callable[[], None]) -> None:
    def to_torch(t, **kw):
        kind, rows = t
        return torch.zeros(4 * rows, 256 if kind == "minp" else 16, dtype=torch.int64)

    with patch.object(ttnn, "to_torch", to_torch, create=True), \
            patch.object(ttnn, "copy_host_to_device_tensor", lambda *a: None, create=True), \
            patch.object(ttnn, "from_torch", lambda *a, **k: "host", create=True):
        test()


def test_every_short_length() -> None:
    for spec_k in (-1, 1, 3, 0):
        a, _ = make_adapter()
        for n in range(1, 21):  # the same server, so the traces of the request before are live
            ask(a, n, spec_k)
            ask(a, 64, spec_k)
        for n in range(1, 21):
            ask(make_adapter()[0], n, spec_k)


def test_reused_prefix() -> None:
    for base, n in ((40, 45), (300, 340), (300, 305)):
        a, log = make_adapter()
        ask(a, base)
        a.runner.restore_gdp_on_device = lambda length: None
        payload = _NemoPrefixPayload(mtp_mask_pt=torch.zeros(1, 1, 1, 4096), last_h_norm=torch.zeros(1, 1, 1, 3072))
        snap = StateSnapshot(length=base, owner_tokens=tuple(range(100, 100 + base)), payload=payload, nbytes=0)
        log.clear()
        a.restore_state(0, snap, list(range(100, 100 + n)))
        assert log == ["mtp_kv_only"], log  # the draft head's row of the last cached token
        ask(a, n, start=base)


def test_mutations() -> None:
    """The two old lines, each on its own, must fail."""
    def old_set_h(self):
        self.sess.execute_trace("set_mtp_h_m1", cq_id=0, blocking=False)

    def old_kv_only(self, token_id, mtp_pos):
        self.sess.execute_trace("mtp_kv_only", cq_id=0, blocking=False)

    for name, old, tests in (
        ("_set_mtp_h_from_m1", old_set_h, (test_every_short_length,)),
        ("step_mtp_kv_only", old_kv_only, (test_every_short_length, test_reused_prefix)),
    ):
        for test in tests:
            with patch.object(NemoChonkSpecRunner, name, old):
                try:
                    test()
                except KeyError:
                    continue
            raise AssertionError(f"{test.__name__} does not notice the old {name}")


def main() -> int:
    for test in (test_every_short_length, test_reused_prefix, test_mutations):
        fake_device(test)
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
