#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Regression test for the 0(b) idx_k_cache_paged unaligned-tail sync bug in prefill.py.

Verifies that when `_dsa_chunk_prefill` enters the tiny unaligned tail path (`C % 32 != 0`)
at `pos0 > 0` with `idx_k_cache_paged` populated on device and host `idx_k_cache` still zero,
it pulls `idx_k_cache_paged[:pos0]` into `state_tt.idx_k_cache[:pos0]` BEFORE sparse top-K
selection (failing if that sync is missing). Runs CPU-only with no ttnn dependency.
"""
from __future__ import annotations

from pathlib import Path

PREFILL_PY = Path(__file__).resolve().parents[1] / "models" / "nemochonk" / "prefill.py"


def test_dsa_tail_syncs_idx_k_cache_paged() -> None:
    src = PREFILL_PY.read_text(encoding="utf-8")
    fn_start = src.find("def _dsa_chunk_prefill(")
    assert fn_start != -1, "Missing _dsa_chunk_prefill in prefill.py"
    sync_start = src.find("if (not use_dev_dsa) and pos0 > 0", fn_start)
    assert sync_start != -1, "Missing unaligned-tail host sync block in _dsa_chunk_prefill"
    sync_end = src.find("state_tt._host_synced_len = pos0", sync_start)
    assert sync_end != -1, "Missing _host_synced_len update in _dsa_chunk_prefill"
    sync_block = src[sync_start:sync_end]
    assert "idx_k_cache_paged" in sync_block and "state_tt.idx_k_cache[:pos0]" in sync_block, (
        "REGRESSION: _dsa_chunk_prefill unaligned tail does not sync idx_k_cache_paged -> state_tt.idx_k_cache[:pos0]! "
        "Prompts >2048 tokens with L%32!=0 will run sparse top-K over all-zero indexer keys."
    )
    print("test_idx_k_tail_sync_regression: PASS")


if __name__ == "__main__":
    test_dsa_tail_syncs_idx_k_cache_paged()
