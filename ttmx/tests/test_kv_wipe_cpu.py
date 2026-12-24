#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Wiping the KV blocks of a new request must not touch the blocks of anyone else.

Runs the real `prepare_blocks` and `copy_lists_of`; the copy kernel is replaced by the same loop over tiles. The indexer keys
were once wiped with half their width, which zeroed the keys of physical blocks p/2..q/2 instead of p..q.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple
from unittest.mock import MagicMock, patch

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: F401  (installs the ttnn stub)

import torch

import ttmx.kernels.kv_block_copy as block_copy
from ttmx.models.nemochonk import batched_runner
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner

BLOCKS, LAYER = 1200, 5
WIDTHS = {"k": 256, "v": 256, "idx_k": 128, "draft_k": 256, "draft_v": 256}


class Tiles:
    """A BF16 tile tensor as one row of 32 numbers per tile (the first column of each row is enough)."""

    dtype = "bf16"

    def __init__(self, shape: Sequence[int], fill: float, layout: str = "tile") -> None:
        self.shape, self.layout = tuple(shape), layout
        rows = shape[0] * shape[1] * shape[2]
        self.tiles = torch.full((rows // 32 * (shape[3] // 32),), fill)

    def buffer_address(self) -> int:
        return id(self)

    def device(self):
        return SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))

    def memory_config(self):
        return SimpleNamespace(buffer_type="dram")

    def zeroed_blocks(self) -> List[int]:
        per_block = self.tiles.view(self.shape[0], -1)
        assert ((per_block == 0).all(1) == (per_block == 0).any(1)).all(), "a block is wiped in part"
        return (per_block == 0).all(1).nonzero().flatten().tolist()


def fake_ttnn() -> MagicMock:
    tt = MagicMock(float32="fp32", bfloat16="bf16", ROW_MAJOR_LAYOUT="rm", TILE_LAYOUT="tile")
    tt.BufferType.DRAM = "dram"
    tt.CoreCoord.side_effect = lambda x, y: (x, y)
    tt.KernelDescriptor.side_effect = lambda **k: SimpleNamespace(**k)
    tt.ProgramDescriptor.side_effect = lambda **k: SimpleNamespace(**k)

    def generic_op(tensors, program) -> None:
        assert program.kernels[0].kernel_source == str(block_copy._KERNEL)
        known = {t.buffer_address(): t for t in tensors}
        assert len(program.kernels[0].runtime_args) in (11, 110), "whole rows of the grid, few or all"
        for _, (source, target, width, src_width, src_col, dst_width, dst_col, layouts, height, pairs, *numbers) in program.kernels[0].runtime_args:
            src, dst = known[source], known[target]
            assert (src_width, src_col, dst_col, height, len(numbers)) == (width, 0, 0, 2, 80) and dst_width == width
            assert layouts == (3 if dst.layout == "rm" else 0) and src.layout == dst.layout
            for s, d in zip(numbers[: 2 * pairs : 2], numbers[1 : 2 * pairs : 2]):
                dst.tiles[2 * d * dst_width : 2 * (d + 1) * dst_width] = src.tiles[2 * s * src_width : 2 * (s + 1) * src_width]

    tt.generic_op.side_effect = generic_op
    return tt


def wiped(blocks: Sequence[int], layout: str = "tile") -> Tuple[Dict[str, List[int]], int]:
    """The physical blocks that are zero in each pool after `prepare_blocks(blocks)`, and the number of launches."""
    pools = {name: Tiles((BLOCKS, 1, 64, w), 1.0, layout if name in ("k", "v") else "tile") for name, w in WIDTHS.items()}
    r = object.__new__(NemoChonkBatchedRunner)
    vars(r).update(
        md=None, _use_shared_dsa_pool=True, dsa_ids=[LAYER], dsa_k_pool={LAYER: pools["k"]}, dsa_v_pool={LAYER: pools["v"]},
        dsa_idx_k_pool={LAYER: pools["idx_k"]}, mtp_k_pool=pools["draft_k"], mtp_v_pool=pools["draft_v"],
        _empty_blocks={(w, l): Tiles((1, 1, 64, w), 0.0, l) for w, l in ((256, "tile"), (256, "rm"), (128, "tile"))},
    )
    tt = fake_ttnn()
    with patch.object(batched_runner, "ttnn", tt), patch.object(block_copy, "ttnn", tt):
        r.prepare_blocks(blocks)
    return {name: pool.zeroed_blocks() for name, pool in pools.items()}, tt.generic_op.call_count


def test_only_the_given_blocks_are_wiped() -> None:
    # The second user of the failing card run (2,600 tokens after one of 2,500), one block, scattered ones, and more than one launch.
    for layout in ("tile", "rm"):
        for blocks, launches in ((list(range(43, 86)), 1), ([7], 1), ([3, 4, 9, 120, 121, 122, 199], 1), (list(range(5, 180)), 1), (list(range(1, 1100)), 2)):
            got, n = wiped(blocks, layout)
            for pool, zero in got.items():
                assert zero == sorted(blocks), f"{pool}, {layout}: wiped {zero}, asked for {blocks}"
            assert n == launches, (len(blocks), n)


def test_wrong_blocks_are_rejected() -> None:
    for blocks in ([5, 0, 6], [-1], [BLOCKS]):
        try:
            wiped(blocks)
        except ValueError as e:
            assert "block" in str(e)
        else:
            raise AssertionError(f"wiped {blocks}")


def test_mutation_the_old_wipe() -> None:
    """With the old width of the indexer keys, the wipe must be seen to hit the first user's blocks."""
    real = block_copy._head

    def half(src, dst, pairs, rows=64):
        head = real(src, dst, pairs, rows)
        return [*head[:2], *([2, 2, 0, 2] if head[2] == 4 else head[2:6]), *head[6:]]

    with patch.object(block_copy, "_head", half):
        got = wiped(list(range(44, 86)))[0]
    assert got["k"] == list(range(44, 86)) and got["idx_k"] == list(range(22, 43)), got


def main() -> int:
    for test in (test_only_the_given_blocks_are_wiped, test_wrong_blocks_are_rejected, test_mutation_the_old_wipe):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
