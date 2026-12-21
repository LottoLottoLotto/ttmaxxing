# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""2,048-aligned immutable tenant-isolated prefix snapshot store."""
from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

from .interfaces import StateSnapshot
from .kv_pool import KVBlockPool


def prefix_token_digest(tokens: Sequence[int], length: int) -> bytes:
    h = hashlib.sha256()
    h.update(struct.pack(f"<{length}i", *tokens[:length]))
    return h.digest()


@dataclass
class _Entry:
    tenant_id: str
    model_id: str
    length: int
    block_ids: Tuple[int, ...]
    epochs: Tuple[int, ...]
    snap: StateSnapshot


class SnapshotStore:
    def __init__(self, align: int = 2048, max_snapshots: int = 32) -> None:
        self.align = int(align)
        self.max_snapshots = int(max_snapshots)
        self._entries: OrderedDict[Tuple[str, str, int, bytes], _Entry] = OrderedDict()
        self.stats: Dict[str, int] = {"queries": 0, "hits": 0, "puts": 0, "evicted": 0, "stale": 0}

    def put(
        self,
        tenant_id: str,
        model_id: str,
        tokens: Sequence[int],
        length: int,
        block_ids: Sequence[int],
        pool: KVBlockPool,
        snap: StateSnapshot,
    ) -> None:
        if self.max_snapshots <= 0 or length <= 0:
            return
        digest = prefix_token_digest(tokens, length)
        key = (tenant_id, model_id, length, digest)
        epochs = tuple(pool.epoch_of(b) for b in block_ids)
        self._entries[key] = _Entry(
            tenant_id=tenant_id,
            model_id=model_id,
            length=length,
            block_ids=tuple(block_ids),
            epochs=epochs,
            snap=snap,
        )
        self._entries.move_to_end(key)
        self.stats["puts"] += 1
        while len(self._entries) > self.max_snapshots:
            self._entries.popitem(last=False)
            self.stats["evicted"] += 1

    def lookup(
        self,
        tenant_id: str,
        model_id: str,
        tokens: Sequence[int],
        pool: KVBlockPool,
    ) -> Optional[Tuple[int, Tuple[int, ...], StateSnapshot]]:
        """Find longest valid snapshot for (tenant_id, model_id) strictly shorter than len(tokens)."""
        self.stats["queries"] += 1
        n = len(tokens)
        if n <= 1 or not self._entries:
            return None
        # Check candidate lengths present for this (tenant_id, model_id), longest first
        lengths = sorted(
            {k[2] for k in self._entries if k[0] == tenant_id and k[1] == model_id and k[2] < n},
            reverse=True,
        )
        for length in lengths:
            digest = prefix_token_digest(tokens, length)
            key = (tenant_id, model_id, length, digest)
            ent = self._entries.get(key)
            if ent is None:
                continue
            if pool.pin_shared_blocks(ent.block_ids, ent.epochs, tenant_id):
                self._entries.move_to_end(key)
                self.stats["hits"] += 1
                return (ent.length, ent.block_ids, ent.snap)
            # Stale block epoch -> remove dead snapshot
            del self._entries[key]
            self.stats["stale"] += 1
        return None

    def evict_tenant(self, tenant_id: str) -> int:
        dead = [k for k in self._entries if k[0] == tenant_id]
        for k in dead:
            del self._entries[k]
        return len(dead)

    def clear(self) -> int:
        n = len(self._entries)
        self._entries.clear()
        return n
