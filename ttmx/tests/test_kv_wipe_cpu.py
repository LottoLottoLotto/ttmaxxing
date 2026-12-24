#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Wiping the KV blocks of a new request must not touch the blocks of anyone else.

Runs the real `prepare_blocks` and `copy_tiles_to_paged_kv`; the copy kernel is replaced by the same loop over tiles. The
indexer keys were wiped with half their width, which zeroed the keys of physical blocks p/2..q/2 instead of p..q.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Dict, List, Sequence
from unittest.mock import MagicMock, patch

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: F401  (installs the ttnn stub)

import torch

import ttmx.kernels.kv_block_copy as block_copy
import ttmx.kernels.kv_tile_copy as tile_copy
from ttmx.models.nemochonk import batched_runner
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner

BLOCKS, LAYER = 200, 5
WIDTHS = {"k": 256, "v": 256, "idx_k": 128}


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
        if program.kernels[0].kernel_source == str(block_copy._KERNEL):
            known = {t.buffer_address(): t for t in tensors}
            for _, (source, target, width, _, _, _, _, layouts, height, pairs, *numbers) in program.kernels[0].runtime_args:
                assert (width, layouts, height) == (8, 3, 2)
                src, dst = known[source], known[target]
                n = dst.tiles.numel() // dst.shape[0]
                for s, d in zip(numbers[: 2 * pairs : 2], numbers[1 : 2 * pairs : 2]):
                    dst.tiles[d * n : (d + 1) * n] = src.tiles[s * n : (s + 1) * n]
            return
        src, dst = tensors
        for _, (_, _, begin, end, offset, _, first, src_width, width) in program.kernels[0].runtime_args:
            assert (first, src_width) == (0, width), "a wipe copies whole rows"
            dst.tiles[offset + begin : offset + end] = src.tiles[begin:end]

    tt.generic_op.side_effect = generic_op
    return tt


def wiped(blocks: Sequence[int], idx_head_dim: int = WIDTHS["idx_k"], layout: str = "tile") -> Dict[str, List[int]]:
    """The physical blocks that are zero in each pool after `prepare_blocks(blocks)`."""
    pools = {name: Tiles((BLOCKS, 1, 64, w), 1.0, layout if name != "idx_k" else "tile") for name, w in WIDTHS.items()}
    r = object.__new__(NemoChonkBatchedRunner)
    vars(r).update(
        md=None, _use_shared_dsa_pool=True, _zero_chunk_rows=2048, dsa_ids=[LAYER], _idx_head_dim=idx_head_dim,
        dsa_k_pool={LAYER: pools["k"]}, dsa_v_pool={LAYER: pools["v"]}, dsa_idx_k_pool={LAYER: pools["idx_k"]},
        _zero_kv_chunk=Tiles((1, 1, 2048, 256), 0.0), _zero_ik_chunk=Tiles((1, 1, 2048, idx_head_dim), 0.0),
        _zero_block=Tiles((1, 1, 64, 256), 0.0, "rm"), mtp_k_pool=None,
    )
    tt = fake_ttnn()
    with patch.object(tile_copy, "ttnn", tt), patch.object(batched_runner, "ttnn", tt), patch.object(block_copy, "ttnn", tt):
        r.prepare_blocks(blocks)
    return {name: pool.zeroed_blocks() for name, pool in pools.items()}


def test_only_the_given_blocks_are_wiped() -> None:
    # The second user of the failing card run (2,600 tokens after one of 2,500), one block, and scattered ones.
    for layout in ("tile", "rm"):
        for blocks in (list(range(43, 86)), [7], [3, 4, 9, 120, 121, 122, 199], list(range(5, 180))):
            for pool, got in wiped(blocks, layout=layout).items():
                assert got == sorted(blocks), f"{pool}, {layout}: wiped {got}, asked for {blocks}"


def test_a_wrong_width_is_rejected() -> None:
    try:
        wiped([7], idx_head_dim=64)
    except ValueError as e:
        assert "head_dim=64" in str(e)
    else:
        raise AssertionError("a copy with half the width of the pool was accepted")


def test_mutation_the_old_wipe() -> None:
    """Without the width check, wiping with the old width must be seen to hit the first user's blocks."""
    real = tile_copy.copy_tiles_to_paged_kv

    def unchecked(src, dst, pos0, C, head_dim):
        shape, dst.shape = dst.shape, (*dst.shape[:-1], head_dim)
        try:
            real(src, dst, pos0, C, head_dim)
        finally:
            dst.shape = shape

    with patch.object(batched_runner, "copy_tiles_to_paged_kv", unchecked):
        got = wiped(list(range(44, 86)), idx_head_dim=64)
    assert got["k"] == list(range(44, 86)) and got["idx_k"] == list(range(22, 43)), got


def main() -> int:
    for test in (test_only_the_given_blocks_are_wiped, test_a_wrong_width_is_rejected, test_mutation_the_old_wipe):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
