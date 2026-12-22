"""CPU unit tests for N4-1 + N6 valid-length padded prefill helpers."""
from __future__ import annotations

import sys
import types
import torch

from unittest.mock import MagicMock

if "ttnn" not in sys.modules:
    sys.modules["ttnn"] = MagicMock()

from ttmx.core.scheduler import PREPARED_CHUNK_LADDER, select_padded_prepared_chunk_size
from ttmx.kernels.grouped_experts import build_group_metadata_cpu


def test_select_padded_prepared_chunk_size():
    for L in (1, 13, 31, 32, 33, 63, 64, 65, 100, 127, 128, 1000, 4096, 4111, 8175, 8187, 33001):
        cap = 4096 if L >= 4096 else 2048
        pos = 0
        chunks = []
        while pos < L:
            vlen, c_pad = select_padded_prepared_chunk_size(L - pos, cap)
            assert 1 <= vlen <= c_pad
            assert c_pad in PREPARED_CHUNK_LADDER, f"c_pad={c_pad} not in {PREPARED_CHUNK_LADDER}"
            chunks.append((vlen, c_pad))
            pos += vlen
        assert pos == L
        # Only the final chunk may have vlen < c_pad
        for vlen, c_pad in chunks[:-1]:
            assert vlen == c_pad
    # Specific expected shapes from design note
    assert select_padded_prepared_chunk_size(100, 2048) == (100, 128)
    assert select_padded_prepared_chunk_size(1000, 2048) == (1000, 1024)
    assert select_padded_prepared_chunk_size(4079, 4096) == (4079, 4096)
    assert select_padded_prepared_chunk_size(233, 4096) == (233, 256)
    print("PASS test_select_padded_prepared_chunk_size")


def test_moe_metadata_excludes_padded_rows():
    C = 128
    vlen = 100
    K = 10
    # Valid rows 0..99 only route to experts 0..19; padded rows 100..127 route to disjoint experts 200..479
    topk_ids = torch.zeros((C, K), dtype=torch.int32)
    for t in range(vlen):
        for k in range(K):
            topk_ids[t, k] = (t * K + k) % 20
    for t in range(vlen, C):
        for k in range(K):
            topk_ids[t, k] = 200 + ((t - vlen) * K + k) % 280
    topk_w = torch.full((C, K), 0.1, dtype=torch.float32)

    meta_v, gmap_v, inv_v, G_v = build_group_metadata_cpu(topk_ids, topk_w, num_experts=512, valid_len=vlen)
    meta_ref, gmap_ref, inv_ref, G_ref = build_group_metadata_cpu(topk_ids[:vlen], topk_w[:vlen], num_experts=512)

    assert G_v == G_ref and (G_v % 128 == 0)
    assert int(meta_v[0, 0, 0, 0].item()) == int(meta_ref[0, 0, 0, 0].item())
    assert torch.equal(meta_v, meta_ref)
    assert torch.equal(gmap_v, gmap_ref)
    assert inv_v.shape == (1, 1, C, 32)
    assert torch.equal(inv_v[:, :, :vlen, :], inv_ref)
    # Padded rows must be strictly -1 (0xffffffff)
    assert (inv_v[:, :, vlen:, :] == -1).all()
    # No padded token id (>= vlen) may appear anywhere in group_map token slots (cols 0..31)
    assert (gmap_v[0, 0, :, :32] < vlen).all()

    # Mutation check: omitting valid_len includes padded rows and enlarges expert union & G
    meta_bad, _, _, G_bad = build_group_metadata_cpu(topk_ids, topk_w, num_experts=512, valid_len=None)
    assert int(meta_bad[0, 0, 0, 0].item()) > int(meta_v[0, 0, 0, 0].item())
    assert G_bad > G_v
    print("PASS test_moe_metadata_excludes_padded_rows (including mutation check)")


if __name__ == "__main__":
    test_select_padded_prepared_chunk_size()
    test_moe_metadata_excludes_padded_rows()
    print("ALL PASSED")
