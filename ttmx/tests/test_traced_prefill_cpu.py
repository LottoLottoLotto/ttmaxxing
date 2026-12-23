#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the traced prefill (`TTMX_TRACED_PREFILL`): what the host prepares, and which prompts take it.

  one graph for all lengths   a recurrent layer with the fixed masks gives the bits of the production code for every length
  KV copy                     one launch brings the rows of all layers, and of the draft head, to the user's blocks
  which prompts               whole prompts of 17 to 128 tokens; the traces outlive the ones that a request captures
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.tests import test_prefix_io_cpu as blocks  # noqa: E402  (installs the ttnn stub)
from ttmx.tests import test_fused_gdp_prefill_cpu as layer_test  # noqa: E402
from ttmx.tests import test_short_prompt_traces_cpu as lone  # noqa: E402

import torch  # noqa: E402

import ttmx.kernels.kv_block_copy as bc  # noqa: E402
from ttmx.core.interfaces import SamplingConfig  # noqa: E402
from ttmx.models.nemochonk.traced_prefill import SIZES, TracedPrefill, host_inputs  # noqa: E402

LENGTHS = (*range(17, 36), 43, 62, 63, 64, 65, 66, 67, 95, 96, 97, 98, 127, 128)


def recurrent_layer(C: int, tokens: int, fixed: bool):
    """Output and states of one layer for a padded prompt, by the production path or with the masks of a trace."""
    tt = layer_test.FakeTTNN()
    state = SimpleNamespace(pos=0, conv_tail3_rm=None, conv_packed=None,
                            S=layer_test.FakeTensor(torch.zeros(1, layer_test.H, layer_test.DK, layer_test.DV), "float32"))
    x = layer_test.FakeTensor(torch.randn((1, 1, C, layer_test.DIM), generator=torch.Generator().manual_seed(tokens)), "bfloat16")
    masks = {n: layer_test.FakeTensor(t, "bfloat16" if t.dtype == torch.bfloat16 else "float32")
             for n, t in host_inputs([5] * tokens, C, 128).items() if n in ("mask_g", "mask_b", "history_sel")}
    with layer_test.on_stub(tt):
        # `prefill_chunked` builds these once for all layers
        options = dict(valid_len=C - 1, valid_masks=masks) if fixed else dict(
            valid_len=tokens, valid_masks=layer_test.gdp.build_gdp_valid_masks("device", C, tokens))
        out = layer_test.make_layer(tt).forward_k2_k3_inplace(x, state, C, {}, **options)
    return out.data[:, :, :tokens], state.S.data, state.conv_tail3_rm.data[:, :, -3:]


def test_one_graph_for_all_lengths() -> None:
    for tokens in LENGTHS:
        C = next(c for c in SIZES if tokens <= c)
        for what, want, got in zip(("output", "S", "conv history"), recurrent_layer(C, tokens, False), recurrent_layer(C, tokens, True)):
            assert want.abs().max() > 0 and torch.equal(want, got), f"{tokens} tokens: {what}"


def test_other_inputs() -> None:
    for n in LENGTHS:
        C = next(c for c in SIZES if n <= c)
        text = list(range(100, 100 + n))
        x = host_inputs(text, C, 128)
        assert x["tokens"].tolist() == [text + [1] * (C - n)] and x["next_tokens"].tolist() == [text[1:] + [1] * (C - n + 1)]
        rows = torch.arange(C * 8, dtype=torch.float32).reshape(C, 8)
        assert torch.equal(x["last_row"][0, 0].float() @ rows, torch.cat([rows[n - 1 : n], rows[n - 2 : n - 1], torch.zeros(30, 8)]))
        for name, width in (("mask_kv", 1), ("mask_ik", 128)):
            assert x[name].shape == (1, 1, C, width) and x[name][0, 0, :n].eq(1).all() and x[name][0, 0, n:].eq(0).all()


class ManyTensors(blocks.FakeTTNN):
    """`generic_op` for a launch whose cores work on different tensors."""

    def generic_op(self, tensors, program):
        known, (kernel,) = {t.buffer_address(): t for t in tensors}, program.kernels
        self.launches = getattr(self, "launches", 0) + 1
        for core, args in kernel.runtime_args:
            if args[7]:
                one = SimpleNamespace(kernels=[SimpleNamespace(compile_time_args=kernel.compile_time_args, runtime_args=[(core, args)])])
                super().generic_op([known[args[0]], known[args[1]]], one)


def test_kv_copy() -> None:
    tt, runner = ManyTensors(), blocks.make_runner(pooled=True)
    own = blocks.make_runner(pooled=True, seed=1).states
    for i, st in enumerate(own[mi] for mi in runner.dsa_ids):
        for j, name in enumerate(("k_cache_paged", "v_cache_paged", "idx_k_cache_paged")):
            setattr(st, name, blocks.cache(200 + 3 * i + j, 2, 128 if j == 2 else 256))
    draft = {"draft_k": blocks.cache(300, 2, 256), "draft_v": blocks.cache(301, 2, 256)}
    traced = SimpleNamespace(runner=runner, states=own, out={64: draft, 128: draft})
    pools = (runner.mtp.k_cache_paged, runner.mtp.v_cache_paged)
    with patch.object(bc, "ttnn", tt):
        for tokens, C, table, drafts in ((43, 64, [17], None), (100, 128, [250, 3], (*pools, [250, 3])), (128, 128, [8, 9], (*pools, [0, 1]))):
            before = {t: t.pages.clone() for t in self_targets(runner)}
            launches = getattr(tt, "launches", 0)
            TracedPrefill._copy_kv(traced, C, tokens, table, drafts)
            assert tt.launches == launches + 1
            sources = [t for mi in runner.dsa_ids for t in (own[mi].k_cache_paged, own[mi].v_cache_paged, own[mi].idx_k_cache_paged)]
            targets = list(zip(sources, self_targets(runner), [table] * len(sources)))
            if drafts:
                targets += [(draft["draft_k"], pools[0], drafts[2]), (draft["draft_v"], pools[1], drafts[2])]
            touched = {id(dst) for _, dst, _ in targets}
            for src, dst, to in targets:
                n, want = dst.pages.shape[1] // blocks.POOL, before[dst]
                for i, block in enumerate(to):
                    want[:, block * n : (block + 1) * n] = src.pages[:, i * n : (i + 1) * n]
                assert torch.equal(dst.pages, want)
            assert all(torch.equal(t.pages, before[t]) for t in before if id(t) not in touched)


def self_targets(runner):
    return [t for mi in runner.dsa_ids for t in (runner.states[mi].k_cache_paged, runner.states[mi].v_cache_paged,
                                                 runner.states[mi].idx_k_cache_paged)] + [runner.mtp.k_cache_paged, runner.mtp.v_cache_paged]


def test_which_prompts() -> None:
    def body() -> None:
        a, _ = lone.make_adapter()
        served = []
        a.runner._num_kv_blocks, a.runner.mtp.k_cache_paged, a.runner.mtp.v_cache_paged = 8, "k", "v"
        a._traced_prefill = SimpleNamespace(
            live=True, serves=TracedPrefill.serves, read_last_h=lambda: torch.zeros(1, 1, 1, 3072),
            prefill=lambda tokens, table, drafts, logit_rows: served.append((len(tokens), drafts is not None)) or torch.zeros(8))
        names = {"prefill_c64_00": 1, "prefill_c128_00": 1}
        a.sess._captured_traces.update(names)
        a.runner.persistent = frozenset(names)
        for spec_k in (-1, 0):
            for n in (16, 17, 64, 65, 128, 129, 3000, 40):
                served.clear()
                lone.ask(a, n, spec_k)  # decodes three steps, so all traces it needs are there
                assert served == ([(n, spec_k != 0)] if 17 <= n <= 128 else []), (n, served)
                assert names.keys() <= a.sess._captured_traces.keys()
        a._prefix_io = SimpleNamespace(resume=lambda *a: None, has_draft_rows=lambda parts: True, resume_drafts=lambda *a: None)
        served.clear()
        lone.ask(a, 100, start=60, prefix_state=["state"])
        a._traced_prefill.live = False
        lone.ask(a, 100)
        assert not served
    lone.fake_device(body)


def main() -> int:
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print(f"PASS {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
