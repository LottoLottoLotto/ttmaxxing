# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Selections of rows for the checks of `nemochonk_sparse_kv_gather.cpp`, on the host and on cards."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch


def selections(K: int, context: int, g: torch.Generator) -> Dict[str, torch.Tensor]:
    """Ascending positions below `context`, at most K, as the search gives them. By name."""
    some = lambda n, below=context: torch.randperm(below, generator=g)[: min(n, below)].sort().values
    runs = torch.zeros(context, dtype=torch.bool)
    for start in torch.randint(0, context, (K // 9,), generator=g).tolist():
        runs[start : start + 1 + start % 17] = True
    found = {
        "nothing": some(0), "one row": some(1), "31 rows": some(31), "32 rows": some(32), "33 rows": some(33),
        "all but one": some(K - 1), "scattered": some(K), "from the start on": torch.arange(min(K, context)), "the last ones": torch.arange(max(0, context - K), context),
        "odd rows": torch.arange(1, context, 2)[:K], "even rows": torch.arange(0, context, 2)[:K], "from row 1 on": torch.arange(1, context)[:K],
        "in runs": runs.nonzero().flatten()[:K], "near the end": context - 1 - some(min(K, context // 2), context // 2).flip(0),
    }
    return found


def inputs(chosen: List[torch.Tensor], blocks_each: int, pool_blocks: int, K: int, g: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(positions [B, K], counts [B, 16], block tables [B, blocks_each]) for one lane per selection; every lane has blocks of
    its own, in any order. What is behind a selection is garbage that no kernel may follow."""
    B = len(chosen)
    idx = torch.randint(0, 1 << 30, (B, K), dtype=torch.int32, generator=g)
    count = torch.zeros((B, 16), dtype=torch.int32)
    for lane, rows in enumerate(chosen):
        idx[lane, : len(rows)] = rows.to(torch.int32)
        count[lane, 0] = len(rows)
    tables = torch.stack([torch.randperm(pool_blocks, generator=g)[:blocks_each] for _ in chosen]).to(torch.int32)
    return idx, count, tables


def pool_rows(rows: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Rows of the pool that hold the given positions of a lane."""
    return table[rows // 64].long() * 64 + rows % 64
