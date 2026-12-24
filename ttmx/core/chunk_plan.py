# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Where a prompt is cut into prefill chunks. Every prefill path of a model must take its chunks from the model's plan.

The chunk size decides which programs run and how sums are ordered, so other cuts give other bits, and in the end other
text. The cuts therefore depend on positions in the prompt only: not on other users, and not on where a prefill resumes.

    full blocks, then the rest: up to half a block in one chunk, more as half a block plus one chunk

The last chunk is padded to the next prepared size. Prompts below `one_row_limit` tokens are not chunked at all.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class ChunkPlan:
    sizes: Tuple[int, ...]  # prepared ones, the largest first: that is a block. Half of it must be there too.
    one_row_limit: int  # whole prompts below this length run through the decode graph, one token per step

    @property
    def block(self) -> int:
        return self.sizes[0]

    @property
    def half_block(self) -> int:
        return self.sizes[0] // 2

    def next(self, pos: int, end: int) -> Tuple[int, int]:
        """(tokens, prepared size) of the chunk that starts at position `pos` of a prompt of `end` tokens."""
        if not 0 <= pos < end:
            raise ValueError(f"no chunk at position {pos} of a prompt of {end} tokens")
        block, half = self.block, self.half_block
        block_start = pos - pos % block
        if end - block_start >= block:
            cut = block_start + block
        elif end - block_start > half and pos < block_start + half:
            cut = block_start + half
        else:
            cut = end
        tokens = cut - pos
        return tokens, min(c for c in self.sizes if c >= tokens)

    def split(self, pos: int, end: int) -> List[Tuple[int, int, int]]:
        """All chunks from `pos` on, as (start, stop, prepared size)."""
        chunks = []
        while pos < end:
            tokens, size = self.next(pos, end)
            chunks.append((pos, pos + tokens, size))
            pos += tokens
        return chunks

    def takes_guess(self, tokens: int) -> bool:
        """Whether a prompt of that many tokens can be prefilled with the expected first token of its answer behind it.

        Both must be in one chunk, which gives the logits of both, and the longer prompt must save its state where it would."""
        half = self.half_block
        return tokens + 1 >= self.one_row_limit and tokens % half != 0 and (tokens + 1) % half != 0

    def is_cut(self, pos: int, end: int) -> bool:
        """Whether a prefill of `end` tokens from 0 has a cut at `pos`, so that resuming there changes nothing."""
        if not 0 < pos < end:
            return False
        block, half = self.block, self.half_block
        return pos % block == 0 or (pos % block == half and end < pos + half)

    def snapshot_point(self, end: int) -> int:
        """Where to save the state of a prompt for longer ones, 0 for nowhere.

        A multiple of a block is a cut of every longer prompt. The cut at half a block serves prompts below a block.
        """
        half = self.half_block
        return end - end % self.block or (half if end >= half else 0)
