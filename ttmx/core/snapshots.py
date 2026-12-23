# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Tenant-salted, compatibility-hashed prefix snapshot store with multi-point restore support."""
from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .interfaces import INTERFACE_VERSION, StateSnapshot
from .kv_pool import KVBlockPool


def make_compat_hash(
    model_id: str,
    quant_mode: str = "release",
    interface_version: int = INTERFACE_VERSION,
) -> str:
    """Compatibility hash binding snapshots to (model_id, quant_mode, INTERFACE_VERSION)."""
    h = hashlib.sha256()
    h.update(f"{model_id}|{quant_mode}|v{int(interface_version)}".encode("utf-8"))
    return h.hexdigest()[:16]


def prefix_token_digest(
    tokens: Sequence[int],
    length: int,
    *,
    tenant_id: str = "default",
    compat_hash: str = "",
) -> bytes:
    """Tenant-salted, compatibility-hashed SHA-256 digest of tokens[:length]."""
    h = hashlib.sha256()
    h.update(tenant_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(compat_hash.encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack(f"<{length}i", *tokens[:length]))
    return h.digest()


def compute_restore_points(
    prompt_len: int,
    *,
    align: int = 2048,
    system_len: int = 0,
    prev_turn_len: int = 0,
) -> List[Tuple[int, str]]:
    """Return ordered (position, kind) restore points: system_root, prev_turn, grid_2048, near_tail."""
    pts: Dict[int, str] = {}
    if 0 < system_len < prompt_len:
        pts[system_len] = "system_root"
    if 0 < prev_turn_len < prompt_len:
        pts[prev_turn_len] = "prev_turn"
    if align > 0:
        pos = align
        while pos < prompt_len:
            pts.setdefault(pos, f"grid_{align}")
            pos += align
        near_tail = (prompt_len // align) * align
        if near_tail > 0 and near_tail < prompt_len:
            pts.setdefault(near_tail, "near_tail")
    if prompt_len > 0:
        pts.setdefault(prompt_len, "full_prompt")
    return sorted(pts.items(), key=lambda kv: kv[0])


@dataclass
class _Entry:
    tenant_id: str
    model_id: str
    compat_hash: str
    length: int
    restore_kind: str
    block_ids: Tuple[int, ...]
    epochs: Tuple[int, ...]
    snap: StateSnapshot


class SnapshotStore:
    def __init__(self, align: int = 2048, max_snapshots: int = 32) -> None:
        self.align = int(align)
        self.max_snapshots = int(max_snapshots)
        self._entries: OrderedDict[Tuple[str, str, str, int, bytes], _Entry] = OrderedDict()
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
        *,
        compat_hash: str = "",
        restore_kind: str = "grid_2048",
    ) -> None:
        if self.max_snapshots <= 0 or length <= 0:
            return
        ch = compat_hash or make_compat_hash(model_id)
        digest = prefix_token_digest(tokens, length, tenant_id=tenant_id, compat_hash=ch)
        key = (tenant_id, model_id, ch, length, digest)
        epochs = tuple(pool.epoch_of(b) for b in block_ids)
        self._entries[key] = _Entry(
            tenant_id=tenant_id,
            model_id=model_id,
            compat_hash=ch,
            length=length,
            restore_kind=restore_kind,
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
        *,
        compat_hash: str = "",
        usable: Callable[[int], bool] = lambda length: True,
    ) -> Optional[Tuple[int, Tuple[int, ...], StateSnapshot]]:
        """Find longest valid snapshot for (tenant_id, model_id, compat_hash) strictly shorter than len(tokens).

        Only lengths that `usable` accepts are considered.
        """
        self.stats["queries"] += 1
        n = len(tokens)
        if n <= 1 or not self._entries:
            return None
        ch = compat_hash or make_compat_hash(model_id)
        lengths = sorted(
            {k[3] for k in self._entries if k[0] == tenant_id and k[1] == model_id and k[2] == ch and k[3] < n and usable(k[3])},
            reverse=True,
        )
        for length in lengths:
            digest = prefix_token_digest(tokens, length, tenant_id=tenant_id, compat_hash=ch)
            key = (tenant_id, model_id, ch, length, digest)
            ent = self._entries.get(key)
            if ent is None:
                continue
            if tuple(tokens[:length]) != ent.snap.owner_tokens:
                continue
            if pool.pin_shared_blocks(ent.block_ids, ent.epochs, tenant_id):
                self._entries.move_to_end(key)
                self.stats["hits"] += 1
                return (ent.length, ent.block_ids, ent.snap)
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
