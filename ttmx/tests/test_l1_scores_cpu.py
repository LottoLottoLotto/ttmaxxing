#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Which tiers keep their scores in L1 is decided once, at the start, by the L1 that is free. If the estimate were too small,
tt-metal would refuse a step at run time; if the choice were not followed, so would it."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ttmx.tests import test_dsa_topk_cpu  # noqa: F401  first: it installs a ttnn stub

import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn

from ttmx.blocks import dsa
from ttmx.kernels import dsa_topk_indices as topk
from ttmx.models.nemochonk import adapter as adapter_module
from ttmx.models.nemochonk.adapter import NemoChonkAdapter

BANKS, POOL = 110, 5828 * 64
TIERS = (8192, 32768, 33024, 65536, 131072, POOL)


def test_the_top_k_fits_the_room_kept_for_it() -> None:
    for B in range(1, 9):
        for rows in (8192, 32768, 131072, POOL):
            fake, sizes = MagicMock(), []
            fake.CBDescriptor.side_effect = lambda total_size, **k: total_size
            fake.ProgramDescriptor.side_effect = lambda kernels, cbs: sizes.append(sum(cbs))
            tensor = SimpleNamespace(shape=(1, 1, B, rows), buffer_address=lambda: 0)
            table = SimpleNamespace(shape=(B, 4096), buffer_address=lambda: 0)
            with patch.object(topk, "ttnn", fake), patch.object(topk, "_is_dram", lambda t: 1):
                topk.run_dsa_topk_pipeline(tensor, tensor, table, *[tensor] * 6, B=B, max_blocks=rows // 64, max_seq_len=262144)
            assert len(sizes) == 4 and max(sizes) <= topk.topk_l1_bytes(), (B, rows, sizes)


def test_the_choice_follows_the_free_bytes() -> None:
    # tt-metal's own check, on a mock device: with the whole pool a step of eight users ran when 1,010,560 bytes were free
    # before it, and was refused with 994,176.
    need = dsa.l1_score_bytes(POOL, BANKS)
    assert 994_176 < need <= 1_010_560, need
    choose = lambda free: dsa.l1_score_rows(free, BANKS, (2048, *TIERS))
    assert choose(1_088_128) == POOL  # a server with 8 slots
    for rows in TIERS:
        enough = dsa.l1_score_bytes(rows, BANKS) + dsa.L1_SCORE_MARGIN
        assert choose(enough - 1) < rows <= choose(enough), rows
    assert choose(100_000) == 0


def scored_in(limit: int, rows: int) -> list:
    layer = object.__new__(dsa.DSALayerTT)
    layer.cfgs, layer.idx_head_dim, layer.l1_score_rows = {"hifi4_fp32": None}, 64, limit
    fake = MagicMock()
    fake.L1_MEMORY_CONFIG, fake.DRAM_MEMORY_CONFIG = "L1", "DRAM"
    with patch.object(dsa, "ttnn", fake):
        layer.index_scores(MagicMock(), MagicMock(), SimpleNamespace(shape=(POOL // 64, 1, 64, 64)), rows)
    return [call.kwargs["memory_config"] for call in fake.matmul.call_args_list]


def make_adapter() -> NemoChonkAdapter:
    a = object.__new__(NemoChonkAdapter)
    a.model = SimpleNamespace(md=None, mixers={3: SimpleNamespace(), 7: SimpleNamespace()})
    pool = SimpleNamespace(idx_k_cache_paged=SimpleNamespace(shape=(POOL // 64, 1, 64, 64)))
    a.runner = SimpleNamespace(dsa_ids=[3, 7], states={3: pool, 7: pool}, _sparse_buckets=[8192, 32768, 65536, 131072],
                               _verify_sparse_buckets=[8192], _verify_max_len=33024, use_lc1_sparse=True)
    a._batched = SimpleNamespace(kv_tiers=(2048, 32768, 131072, 262144))
    return a


def test_steps_follow_the_choice() -> None:
    def view(free: int):
        return patch.object(adapter_module.ttnn, "device", SimpleNamespace(
            get_memory_view=lambda *a: SimpleNamespace(largest_contiguous_bytes_free_per_bank=free, num_banks=BANKS)), create=True)

    a = make_adapter()
    for free, limit in ((1_088_128, POOL), (1_000_000, 262144), (800_000, 131072), (0, 0)):
        with view(free):
            a._place_scores()
            a._check_l1()
        assert {m.l1_score_rows for m in a.model.mixers.values()} == {limit} and a.l1_scores["rows"] == limit, (free, a.l1_scores)
        for rows in TIERS:
            assert scored_in(limit, rows) == ["L1" if rows <= limit else "DRAM"] * 2, (limit, rows)
    with view(1_088_128), patch.dict(os.environ, TTMX_L1_SCORES="0"):
        a._place_scores()
    assert a.l1_scores["rows"] == 0
    with view(1_088_128):
        a._place_scores()
    with view(1_010_000):  # something else took the room since
        try:
            a._check_l1()
        except RuntimeError:
            return
    raise AssertionError("the start went on although the scores have no room")


def main() -> int:
    for test in (test_the_top_k_fits_the_room_kept_for_it, test_the_choice_follows_the_free_bytes, test_steps_follow_the_choice):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
