#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Behavioural test for `sync_paged_kv_to_host_for_tail` in `ttmx/models/nemochonk/prefill.py`.

Runs the real sync function against a lightweight torch-backed `ttnn` stub with known
distinct values per physical block & row across:
  1. Contiguous block table, `pos0` not a multiple of 64 (e.g. 2048 + 13 = 2061, partial last block)
  2. Fragmented non-contiguous block table, `pos0` not a multiple of 64 (e.g. 205 = 3*64 + 13)
  3. Unpooled (`block_table=None`) mode, `pos0 = 141` (2*64 + 13)
Verifies K, V, and `idx_k` host mirrors match exact expected rows (`max_abs == 0.0`),
rows >= pos0 remain untouched, and `_host_synced_len == pos0`.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class _FakeTTTensor:
    layout = "tile"

    def __init__(self, data: torch.Tensor) -> None:
        self.data = data
        self.shape = tuple(data.shape)
        self.deallocated = False

    def deallocate(self, force: bool = False) -> None:
        self.deallocated = True


class _FakeTTNN:
    @staticmethod
    def reshape(t: _FakeTTTensor, shape: Tuple[int, ...]) -> _FakeTTTensor:
        return _FakeTTTensor(t.data.reshape(*shape))

    @staticmethod
    def slice(t: _FakeTTTensor, starts: List[int], ends: List[int]) -> _FakeTTTensor:
        s0, s1, s2, s3 = starts
        e0, e1, e2, e3 = ends
        return _FakeTTTensor(t.data[s0:e0, s1:e1, s2:e2, s3:e3].clone())

    @staticmethod
    def get_device_tensors(t: _FakeTTTensor) -> List[_FakeTTTensor]:
        return [t]

    @staticmethod
    def to_torch(t: _FakeTTTensor) -> torch.Tensor:
        return t.data.clone()


class _FakeDSAState:
    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        idx_head_dim: int,
        max_host_len: int,
        block_table: Optional[Tuple[int, ...]],
    ) -> None:
        self.block_size = block_size
        self.block_table = block_table
        self._host_synced_len = 0

        # Populate every physical block & row with unique deterministic values so any wrong
        # offset, skipped block, or skipped idx_k sync causes an immediate mismatch.
        k_raw = torch.zeros((num_blocks, 1, block_size, 256), dtype=torch.bfloat16)
        v_raw = torch.zeros((num_blocks, 1, block_size, 256), dtype=torch.bfloat16)
        ik_raw = torch.zeros((num_blocks, 1, block_size, idx_head_dim), dtype=torch.bfloat16)
        for b in range(num_blocks):
            rows = torch.arange(block_size, dtype=torch.float32).unsqueeze(-1)
            cols_kv = torch.arange(256, dtype=torch.float32).unsqueeze(0) * 0.001
            cols_ik = torch.arange(idx_head_dim, dtype=torch.float32).unsqueeze(0) * 0.01
            k_raw[b, 0] = (b * 100.0 + rows + cols_kv).to(torch.bfloat16)
            v_raw[b, 0] = (b * 200.0 + rows + cols_kv + 0.5).to(torch.bfloat16)
            ik_raw[b, 0] = (b * 300.0 + rows + cols_ik + 0.25).to(torch.bfloat16)

        self.k_cache_paged = _FakeTTTensor(k_raw)
        self.v_cache_paged = _FakeTTTensor(v_raw)
        self.idx_k_cache_paged = _FakeTTTensor(ik_raw)
        self.k_flat_host = torch.full((max_host_len, 256), -512.0, dtype=torch.bfloat16)
        self.v_flat_host = torch.full((max_host_len, 256), -512.0, dtype=torch.bfloat16)
        self.idx_k_cache = torch.full((max_host_len, idx_head_dim), -512.0, dtype=torch.float32)


def _import_sync_fn():
    # Allow importing prefill.py in CPU-only venv where `ttnn` is not installed
    if "ttnn" not in sys.modules:
        class _DummyAttr:
            def __getattr__(self, _name: str):
                return self
            def __call__(self, *args, **kwargs):
                return self
        _dummy = _DummyAttr()
        class _StubMod(types.ModuleType):
            def __getattr__(self, _name: str):
                return _dummy
        sys.modules["ttnn"] = _StubMod("ttnn")
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn: fn  # type: ignore[attr-defined]
    from ttmx.models.nemochonk.prefill import sync_paged_kv_to_host_for_tail
    return sync_paged_kv_to_host_for_tail


def _expected_rows(st: _FakeDSAState, pos0: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = st.block_size
    n_blk = (pos0 + bs - 1) // bs
    bt = st.block_table if st.block_table is not None else tuple(range(n_blk))
    ek = torch.empty((pos0, 256), dtype=torch.bfloat16)
    ev = torch.empty((pos0, 256), dtype=torch.bfloat16)
    eik = torch.empty((pos0, st.idx_k_cache.shape[1]), dtype=torch.float32)
    for bi in range(n_blk):
        p_blk = bt[bi]
        l0 = bi * bs
        l1 = min(pos0, l0 + bs)
        cnt = l1 - l0
        ek[l0:l1] = st.k_cache_paged.data[p_blk, 0, :cnt, :]
        ev[l0:l1] = st.v_cache_paged.data[p_blk, 0, :cnt, :]
        eik[l0:l1] = st.idx_k_cache_paged.data[p_blk, 0, :cnt, :].float()
    return ek, ev, eik


def _run_case(name: str, num_blocks: int, pos0: int, bt: Optional[Tuple[int, ...]]) -> None:
    sync_fn = _import_sync_fn()
    st = _FakeDSAState(num_blocks=num_blocks, block_size=64, idx_head_dim=64, max_host_len=pos0 + 64, block_table=bt)
    sync_fn(st, idx_head_dim=64, pos0=pos0, ttnn_mod=_FakeTTNN)

    assert st._host_synced_len == pos0, f"{name}: _host_synced_len={st._host_synced_len} != {pos0}"
    ek, ev, eik = _expected_rows(st, pos0)
    dk = float((st.k_flat_host[:pos0].float() - ek.float()).abs().max().item())
    dv = float((st.v_flat_host[:pos0].float() - ev.float()).abs().max().item())
    dik = float((st.idx_k_cache[:pos0] - eik).abs().max().item())
    assert dk == 0.0, f"{name}: K mismatch max_abs={dk}"
    assert dv == 0.0, f"{name}: V mismatch max_abs={dv}"
    assert dik == 0.0, f"{name}: idx_K mismatch max_abs={dik}"
    # Unwritten tail rows beyond pos0 must remain untouched (-512.0 sentinel)
    assert float(st.k_flat_host[pos0].float().max().item()) == -512.0, f"{name}: overwrote row >= pos0 in K"
    assert float(st.idx_k_cache[pos0].max().item()) == -512.0, f"{name}: overwrote row >= pos0 in idx_K"


def test_dsa_tail_sync_behavioural() -> None:
    # 1. Contiguous non-zero-based block table, pos0 = 2048 + 13 = 2061 (32 full blocks + 13-row partial block)
    bt_contig = tuple(range(5, 5 + 34))
    _run_case("contiguous_2061", num_blocks=48, pos0=2061, bt=bt_contig)

    # 2. Fragmented non-contiguous block table, pos0 = 3*64 + 13 = 205 (partial last block + multiple runs)
    bt_frag = (15, 2, 19, 7, 4, 21)
    _run_case("fragmented_205", num_blocks=24, pos0=205, bt=bt_frag)

    # 3. Unpooled (bt=None), pos0 = 2*64 + 13 = 141
    _run_case("unpooled_141", num_blocks=8, pos0=141, bt=None)

    print("test_idx_k_tail_sync_regression: PASS (behavioural: contiguous 2061, fragmented 205, unpooled 141)")


if __name__ == "__main__":
    test_dsa_tail_sync_behavioural()
