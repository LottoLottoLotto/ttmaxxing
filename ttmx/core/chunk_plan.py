# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Where a prompt is cut into prefill chunks. Every prefill path must take its chunks from here.

The chunk size decides which programs run and how sums are ordered, so other cuts give other bits, and in the end other
text. The cuts therefore depend on positions in the prompt only: not on other users, and not on where a prefill resumes.

    full blocks of 4,096 tokens, then the rest: up to 2,048 tokens in one chunk, more as 2,048 plus one chunk

The last chunk is padded to the next prepared size. Prompts below ONE_ROW_PROMPT_LIMIT tokens are not chunked at all.
"""
from __future__ import annotations

from typing import List, Tuple

PREPARED_CHUNK_LADDER: Tuple[int, ...] = (4096, 2048, 1024, 512, 256, 128, 64)
BLOCK = PREPARED_CHUNK_LADDER[0]
HALF_BLOCK = BLOCK // 2
# Whole prompts below this length run through the decode graph, one token per step.
ONE_ROW_PROMPT_LIMIT = 17


def next_prefill_chunk(pos: int, end: int) -> Tuple[int, int]:
    """(tokens, prepared size) of the chunk that starts at position `pos` of a prompt of `end` tokens."""
    if not 0 <= pos < end:
        raise ValueError(f"no chunk at position {pos} of a prompt of {end} tokens")
    block_start = pos - pos % BLOCK
    if end - block_start >= BLOCK:
        cut = block_start + BLOCK
    elif end - block_start > HALF_BLOCK and pos < block_start + HALF_BLOCK:
        cut = block_start + HALF_BLOCK
    else:
        cut = end
    tokens = cut - pos
    return tokens, min(c for c in PREPARED_CHUNK_LADDER if c >= tokens)


def prefill_chunks(pos: int, end: int) -> List[Tuple[int, int, int]]:
    """All chunks from `pos` on, as (start, stop, prepared size)."""
    chunks = []
    while pos < end:
        tokens, size = next_prefill_chunk(pos, end)
        chunks.append((pos, pos + tokens, size))
        pos += tokens
    return chunks


def takes_guess(tokens: int) -> bool:
    """Whether a prompt of that many tokens can be prefilled with the expected first token of its answer behind it.

    Both must be in one chunk, which gives the logits of both, and the longer prompt must save its state where it would."""
    return tokens + 1 >= ONE_ROW_PROMPT_LIMIT and tokens % HALF_BLOCK != 0 and (tokens + 1) % HALF_BLOCK != 0


def is_chunk_cut(pos: int, end: int) -> bool:
    """Whether a prefill of `end` tokens from 0 has a cut at `pos`, so that resuming there changes nothing."""
    if not 0 < pos < end:
        return False
    return pos % BLOCK == 0 or (pos % BLOCK == HALF_BLOCK and end < pos + HALF_BLOCK)


def snapshot_point(end: int) -> int:
    """Where to save the state of a prompt for longer ones, 0 for nowhere.

    A multiple of 4,096 is a cut of every longer prompt. The cut at 2,048 serves prompts below 4,096 tokens.
    """
    return end - end % BLOCK or (HALF_BLOCK if end >= HALF_BLOCK else 0)
