#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""A prompt that the server prefills chunk by chunk uses the same conv kernel as one prefilled in a single call.

The GDP conv of a chunk needs the last 3 rows before it (`conv_tail3_rm`). Without them the layer falls back to another
kernel, which rounds differently. Runs the real adapter and `prefill_chunked` on a fake ttnn; the GDP layer is replaced
by the few lines that choose the kernel.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, List, Tuple
from unittest.mock import MagicMock, patch

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: F401  (installs the ttnn stub)

import torch

from ttmx.blocks.gdp import GDPStateTT
from ttmx.core.chunk_plan import prefill_chunks
from ttmx.core.interfaces import SamplingConfig
from ttmx.models.nemochonk import adapter as adapter_mod
from ttmx.models.nemochonk.adapter import NemoChonkAdapter
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner

Kernels = List[Tuple[int, str]]  # (chunk size, conv kernel)


class Tensor(MagicMock):
    """A device tensor that knows whether it is still allocated."""

    live: List["Tensor"] = []

    @classmethod
    def new(cls) -> "Tensor":
        t = cls()
        t.deallocate = lambda force=True: cls.live.remove(t)
        cls.live.append(t)
        return t


class Gdp:
    """What GDPLayerTT.forward_k2_k3_inplace does with the conv history."""

    def __init__(self) -> None:
        self.kernels: Kernels = []

    def init_state(self, **kw) -> GDPStateTT:
        return GDPStateTT(conv_q=[], conv_k=[], conv_v=[], S=Tensor.new(), conv_packed=Tensor.new())

    def forward_k2_k3_inplace(self, x, state, C, bufs, valid_len=None, **kw):
        parallel = state.pos == 0 or state.conv_tail3_rm is not None
        self.kernels.append((C, "parallel" if parallel else "fallback"))
        if parallel:
            if state.conv_tail3_rm is not None:
                state.conv_tail3_rm.deallocate(False)
            state.conv_tail3_rm = Tensor.new()
        state.pos += valid_len or C
        return MagicMock()


def make() -> Tuple[NemoChonkAdapter, Gdp]:
    Tensor.live.clear()
    gdp = Gdp()
    model = MagicMock()
    model.blocks = [SimpleNamespace(mixer_type="M", mixer_idx=0, ffn_type=None, ffn_idx=None)]
    model.mixers, model.use_k1 = {0: gdp}, False
    model.attn_read_facs, model.attn_write_facs, model.readout_facs = {0: [1.0] * 3}, {0: ([1.0] * 3, [1.0] * 3)}, [1.0] * 3
    a = object.__new__(NemoChonkAdapter)
    vars(a).update(
        model=model, sess=MagicMock(), runner=None, _solo_active=False, _slot_prefill_states={}, _slot_extra_live={}, _slot_state={},
        _pf_gdp_pool={0: gdp.init_state()}, _pf_z0_S=None, _pf_z0_cp=None,
        _batched=MagicMock(batch_buckets=(2, 4), dsa_ids=[], dsa_states=[{} for _ in range(4)], _trace_names={}, drafts=None, _trace_arena=MagicMock(unsafe=True)),
    )
    a._batched._trace_arena.account_for_programs.side_effect = lambda session, check: check(0)
    return a, gdp


def run(a: NemoChonkAdapter, slot: int, n: int, start: int, stop: int) -> None:
    ids = list(range(n))
    a.prefill_chunk(slot, ids[start:stop], start, (), SamplingConfig(), is_final=stop == n, full_prompt_ids=ids)


def one_call(n: int) -> Kernels:
    a, gdp = make()
    prefill_chunked(
        a.model, list(range(n)), {0: gdp.init_state()}, session=a.sess, aligned_wy_split=True, pad_to_prepared_ladder=True,
        compute_logits=False,
    )
    return gdp.kernels


def on_fake_device(test) -> None:
    logits = torch.zeros(1, 1, 32, 3072)
    with patch.object(adapter_mod.ttnn, "to_torch", lambda *a, **k: logits, create=True), \
            patch.object(adapter_mod.ttnn, "get_device_tensors", lambda t: [t], create=True), \
            patch("ttmx.models.nemochonk.prefill.exact_rmsnorm", lambda *a, **k: MagicMock()), \
            patch("ttmx.models.nemochonk.prefill.all_gather_tp", lambda *a, **k: MagicMock()):
        test()
    print(f"PASS {test.__name__}", flush=True)


def test_chunk_by_chunk_equals_one_call() -> None:
    for n in (64, 2048, 2100, 2164, 4096, 4111, 6200, 12300):
        expected = one_call(n)
        a, gdp = make()
        for start, stop, _ in prefill_chunks(0, n):
            run(a, 1, n, start, stop)
        assert gdp.kernels == expected, (n, gdp.kernels)
        assert {k for _, k in gdp.kernels} == {"parallel"}, (n, gdp.kernels)
        assert len(Tensor.live) == 2, "only the pooled state may stay allocated"


def test_two_prompts_in_turns_and_a_cancelled_one() -> None:
    a, gdp = make()
    for start, stop in ((0, 4096), (4096, 6144)):
        run(a, 1, 6200, start, stop)
        run(a, 2, 6200, start, stop)
    a.reset_slot(2)  # cancelled before its last chunk
    run(a, 1, 6200, 6144, 6200)
    assert {k for _, k in gdp.kernels} == {"parallel"} and len(gdp.kernels) == 5, gdp.kernels
    assert len(Tensor.live) == 2, "a cancelled prompt must free its state"
    run(a, 1, 2100, 0, 2048)
    a.reset_slot(1)
    assert len(Tensor.live) == 2


def test_the_middle_of_a_lone_prompt_waits_for_nothing() -> None:
    """A read lets the device run dry between two chunks. Nor may a chunk upload buffers that only the row-by-row kernels use."""
    a, gdp = make()
    runner = SimpleNamespace(model=a.model, md=MagicMock(), sess=MagicMock(_captured_traces={}), states={0: gdp.init_state()}, mtp=None, gdp_ids=[0], can_verify=lambda n: False,
                             _release_own_traces=lambda: None, drop_deferred_traces=lambda: None, reset_states=lambda: None)
    runner.prefill_chunked_suffix = lambda *args, **kw: NemoChonkSpecRunner.prefill_chunked_suffix(runner, *args, **kw)
    a.runner, a._batched, ids, uploads, reads = runner, None, list(range(12000)), [], []
    with patch.object(adapter_mod.ttnn, "from_torch", lambda t, **k: uploads.append(t.numel()) or MagicMock(), create=True), \
            patch.object(adapter_mod.ttnn, "to_torch", lambda *args, **k: reads.append(args), create=True):
        for start in (0, 4096):
            a.prefill_chunk(0, ids[start : start + 4096], start, (), SamplingConfig(temperature=0.0, spec_k=0), is_final=False, full_prompt_ids=ids)
    assert gdp.kernels == [(4096, "parallel")] * 2 and not reads, (gdp.kernels, len(reads))
    assert uploads == [4096] * 2, uploads  # the tokens


def test_arena_check_sees_every_history() -> None:
    """While a prompt yields to the live traces, the arena check needs the histories of the other prompts too."""
    a, _ = make()
    a._batched._trace_names = {2: "m3a_batched_2"}
    a.sess.prog_cache_grew = lambda: 0
    run(a, 1, 6200, 0, 4096)
    held = a._slot_prefill_states[1][0].conv_tail3_rm
    seen: List[Any] = []
    a.model.blocks = a.model.blocks * 2  # a yield happens between two layers
    ids = list(range(6200))
    a.prefill_chunk(
        2, ids[:4096], 0, (), SamplingConfig(), is_final=False, full_prompt_ids=ids, block_yield_cb=seen.append,
        block_yield_budget_s=0.0,
    )
    assert seen and all(sum(t is held for _, t in live) == 1 for live in seen), "history of slot 1 is not listed"
    left = a._batched._trace_arena.assert_post_prefill_zero_leak.call_args.kwargs["extra_live_tensors"]
    for slot in (1, 2):
        assert sum(t is a._slot_prefill_states[slot][0].conv_tail3_rm for _, t in left) == 1, (slot, left)


def test_mutation_history_not_listed() -> None:
    with patch.object(NemoChonkAdapter, "_conv_histories", lambda self, except_slot=None: []):
        try:
            test_arena_check_sees_every_history()
        except AssertionError as exc:
            assert "not listed" in str(exc), exc
            return
    raise AssertionError("mutation not caught")


def test_mutation_history_freed_after_each_call() -> None:
    def old(model, toks, states, *args, **kw) -> Any:
        out = prefill_chunked(model, toks, states, *args, **kw)
        if not kw["sync_final_device_state"] and states[0].conv_tail3_rm is not None:
            states[0].conv_tail3_rm.deallocate(True)
            states[0].conv_tail3_rm = None
        return out

    with patch.object(adapter_mod, "prefill_chunked", old):
        try:
            test_chunk_by_chunk_equals_one_call()
        except AssertionError as exc:
            assert "fallback" in str(exc), exc
            return
    raise AssertionError("mutation not caught")


def main() -> int:
    for test in (
        test_chunk_by_chunk_equals_one_call, test_two_prompts_in_turns_and_a_cancelled_one,
        test_the_middle_of_a_lone_prompt_waits_for_nothing, test_mutation_history_freed_after_each_call, test_arena_check_sees_every_history, test_mutation_history_not_listed,
    ):
        on_fake_device(test)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
