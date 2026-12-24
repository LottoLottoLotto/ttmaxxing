# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Prompt prefixes in host memory, so that a prompt that starts like an earlier one is not computed again.

A prefix ends at a cut of the model's `ChunkPlan`: only there does a resumed prompt run the chunks it would run from the start, and
give the same bits. It consists of the KV rows of its tokens and of the model's recurrent state after its last token.
KV rows are kept once per segment of a block (4,096 tokens) and shared by all prefixes that begin with them. A state exists only
where one was saved. Tokens that the model generated are never part of a prefix: decode writes their KV rows with other
sums than prefill does.

`PrefixStore` is the memory. `PrefixCache` moves prefixes between it and the device, one bounded slice at a time, so that
decode steps can run in between. Only the thread that drives the device may use it, except for `evict_tenant`.
"""
from __future__ import annotations

import hashlib
import sys
import threading
import time
from array import array
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

from .chunk_plan import ChunkPlan
from .kv_pool import KVBlockPool

STATE_EVERY = 4  # blocks: long prompts also save their state at these cuts, for prompts that share only a part
SAVE_SHARE = 0.10  # of the time, while requests are running
RESTORE_SLICE_S = 0.012  # like a wipe slice
DEFAULT_BUDGET_GB = 64.0


class Part(NamedTuple):
    """A piece of a prefix as the model's adapter reads and writes it. The store looks at its size only."""

    data: Any
    nbytes: int


class Segment(NamedTuple):
    start: int
    end: int
    kv: List[Part]


class Prefix(NamedTuple):
    cut: int
    segments: List[Segment]
    state: List[Part]


@dataclass(eq=False)
class _Node:
    parent: Optional["_Node"]
    key: bytes
    segment: Segment
    children: int = 0
    state: Optional[List[Part]] = None


def _size(parts: Sequence[Part]) -> int:
    return sum(p.nbytes for p in parts)


class PrefixStore:
    """Prefixes by tenant and tokens, within `budget_bytes`. Safe to use from several threads.

    The least recently used states go first, and with each the segments that no other state needs.
    """

    def __init__(self, budget_bytes: int, chunks: ChunkPlan) -> None:
        self.chunks = chunks
        self.budget_bytes = max(0, int(budget_bytes))
        self.used_bytes = 0
        self._nodes: Dict[bytes, _Node] = {}
        self._states: "OrderedDict[bytes, str]" = OrderedDict()  # node key -> tenant, least recently used first
        self._lock = threading.RLock()
        self.counts = {"lookups": 0, "hits": 0, "hit_tokens": 0, "saved": 0, "evicted": 0, "too_large": 0}

    def _path(self, tenant: str, tokens: Sequence[int]) -> List[Tuple[int, int, bytes]]:
        """(start, end, key) of every segment. A key stands for the tenant and all tokens up to `end`."""
        n = len(tokens)
        block, half = self.chunks.block, self.chunks.half_block
        ends = list(range(block, n + 1, block)) or ([half] if n >= half else [])
        key, start, path = hashlib.sha256(tenant.encode("utf-8")).digest(), 0, []
        for end in ends:
            key = hashlib.sha256(key + array("q", tokens[start:end]).tobytes()).digest()
            path.append((start, end, key))
            start = end
        return path

    def saved_tokens(self, tenant: str, tokens: Sequence[int]) -> int:
        """How much of `tokens` `find` would give now. Changes nothing."""
        best, path = 0, self._path(tenant, tokens) if self._nodes else ()
        with self._lock:
            for _, end, key in path:
                node = self._nodes.get(key)
                if node is None:
                    break
                if node.state is not None and self.chunks.is_cut(end, len(tokens)):
                    best = end
        return best

    def find(self, tenant: str, tokens: Sequence[int]) -> Optional[Prefix]:
        """The longest prefix of `tokens` that a prefill can resume from."""
        with self._lock:
            self.counts["lookups"] += 1
            best = None
            for _, end, key in self._path(tenant, tokens):
                node = self._nodes.get(key)
                if node is None:
                    break
                if node.state is not None and self.chunks.is_cut(end, len(tokens)):
                    best = node
            if best is None:
                return None
            self._states.move_to_end(best.key)
            self.counts["hits"] += 1
            self.counts["hit_tokens"] += best.segment.end
            segments, node = [], best
            while node is not None:
                segments.append(node.segment)
                node = node.parent
            return Prefix(best.segment.end, segments[::-1], best.state)

    def save_points(self, tenant: str, tokens: Sequence[int], resumed_at: int = 0) -> Tuple[int, ...]:
        """The cuts at which the prefill of `tokens` should save its state: the last one, every `STATE_EVERY` blocks,
        and where the prompt leaves the path of an earlier one, because others may branch off there too."""
        if not self.budget_bytes:
            return ()
        with self._lock:
            every = STATE_EVERY * self.chunks.block
            wanted: Set[int] = {self.chunks.snapshot_point(len(tokens)), *range(every, len(tokens) + 1, every)}
            has_state: Set[int] = set()
            common = 0
            for _, end, key in self._path(tenant, tokens):
                node = self._nodes.get(key)
                if node is None:
                    wanted.add(common)
                    break
                common = end
                if node.state is not None:
                    has_state.add(end)
            return tuple(sorted(c for c in wanted - has_state if c > resumed_at))

    def missing(self, tenant: str, tokens: Sequence[int], cut: int) -> List[Tuple[int, int]]:
        """(start, end) of the segments up to `cut` whose KV rows are not here."""
        with self._lock:
            return [(a, b) for a, b, key in self._path(tenant, tokens[:cut]) if key not in self._nodes]

    def put(self, tenant: str, tokens: Sequence[int], cut: int, segments: Sequence[Segment], state: List[Part]) -> bool:
        """Add a prefix. `segments` are those that `missing` named. Returns whether the prefix is here now."""
        new = {(s.start, s.end): s for s in segments}
        with self._lock:
            path = self._path(tenant, tokens[:cut])
            absent = [(a, b) for a, b, key in path if key not in self._nodes]
            if not path or path[-1][1] != cut or any(at not in new for at in absent):
                return False  # an earlier segment was evicted while this prefix was being saved
            if _size(state) + sum(_size(s.kv) for s in (new.get((a, b)) or self._nodes[k].segment for a, b, k in path)) > self.budget_bytes:
                self.counts["too_large"] += 1
                return False
            parent = None
            for a, b, key in path:
                node = self._nodes.get(key)
                if node is None:
                    node = self._nodes[key] = _Node(parent, key, new[a, b])
                    self.used_bytes += _size(node.segment.kv)
                    if parent is not None:
                        parent.children += 1
                parent = node
            if parent.state is None:
                parent.state = state
                self.used_bytes += _size(state)
                self.counts["saved"] += 1
            self._states[parent.key] = tenant
            self._states.move_to_end(parent.key)
            while self.used_bytes > self.budget_bytes:
                self._drop(next(iter(self._states)))
                self.counts["evicted"] += 1
            return True

    def _drop(self, key: bytes) -> None:
        """Remove a state, and the segments that lead to no other state."""
        del self._states[key]
        node: Optional[_Node] = self._nodes[key]
        self.used_bytes -= _size(node.state)
        node.state = None
        while node is not None and node.state is None and not node.children:
            del self._nodes[node.key]
            self.used_bytes -= _size(node.segment.kv)
            node = node.parent
            if node is not None:
                node.children -= 1

    def evict_tenant(self, tenant: str) -> int:
        with self._lock:
            mine = [key for key, owner in self._states.items() if owner == tenant]
            for key in mine:
                self._drop(key)
            return len(mine)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {"budget_gb": round(self.budget_bytes / 1e9, 3), "used_gb": round(self.used_bytes / 1e9, 3),
                    "prefixes": len(self._states), "segments": len(self._nodes), **self.counts}


@dataclass(eq=False)
class _Save:
    tenant: str
    tokens: Tuple[int, ...]
    cut: int
    blocks: List[int]  # held in the pool until the save ends
    state_reads: Deque[Callable[[], Part]]
    state: List[Part] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)
    kv_reads: Optional[Deque[Tuple[Segment, int]]] = None  # (segment, part); None until the state is here
    dead: bool = False


class Restore:
    """The KV rows of a prefix on their way into the blocks of a request."""

    def __init__(self, prefix: Prefix, blocks: Sequence[int], block_size: int) -> None:
        self.prefix = prefix
        self.writes: Deque[Tuple[int, List[int], int, Part]] = deque(
            (s.start // block_size, list(blocks[s.start // block_size : s.end // block_size]), i, part)
            for s in prefix.segments for i, part in enumerate(s.kv))


class PrefixCache:
    """Saves prefixes while requests run and brings them back.

    The adapter must provide `kv_parts(n_blocks)`, `read_kv(first, blocks, part)` and `write_kv(first, blocks, part, data)`,
    where `blocks` hold the rows of the logical blocks `first`, `first + 1`, ..., and in `prefill_chunk` the arguments
    `save_at`, `on_saved` and `prefix_state`. The reads that `on_saved` receives use one buffer on the device: they must
    be done before the next state is saved or restored (`finish_state`).
    """

    def __init__(self, store: PrefixStore, adapter: Any, pool: KVBlockPool) -> None:
        self.store, self.adapter, self.pool = store, adapter, pool
        self._saves: Deque[_Save] = deque()
        self._lock = threading.Lock()
        self._next_slice = 0.0
        self.errors = 0

    @property
    def enabled(self) -> bool:
        return self.store.budget_bytes > 0

    @property
    def saving(self) -> bool:
        return bool(self._saves)

    def find(self, tenant: str, tokens: Sequence[int], blocks: Sequence[int]) -> Optional[Restore]:
        """The longest usable prefix of `tokens`, to be written to the first of `blocks`."""
        prefix = self.store.find(tenant, tokens) if self.enabled else None
        return Restore(prefix, blocks, self.pool.block_size) if prefix is not None else None

    def restore_slice(self, restore: Restore, budget_s: float = RESTORE_SLICE_S) -> None:
        """Write KV rows for about `budget_s`."""
        end = time.perf_counter() + budget_s
        while restore.writes:
            first, blocks, part, data = restore.writes.popleft()
            self.adapter.write_kv(first, blocks, part, data)
            if time.perf_counter() >= end:
                return

    def start_save(self, tenant: str, tokens: Sequence[int], cut: int, blocks: Sequence[int],
                   state_reads: Sequence[Callable[[], Part]]) -> None:
        """Save the first `cut` tokens, whose state the device has just set aside. Keeps their blocks from being reused."""
        held = list(blocks[: cut // self.pool.block_size])
        self.pool.hold_blocks(held)
        with self._lock:
            self._saves.append(_Save(tenant, tuple(tokens[:cut]), cut, held, deque(state_reads)))

    def finish_state(self) -> None:
        """Read the state that waits in the device's buffer, if there is one."""
        for save in list(self._saves):
            while save.state_reads and not save.dead:
                self._guarded(save, lambda: save.state.append(save.state_reads.popleft()()))

    def save_slice(self, *, urgent: bool) -> bool:
        """Do one slice of the oldest save and return whether there was one. Unless `urgent`, take only a small share of
        the time."""
        with self._lock:
            save = self._saves[0] if self._saves else None
        t0 = time.perf_counter()
        if save is None or not (urgent or t0 >= self._next_slice):
            return False
        if save.dead or self._guarded(save, lambda: self._advance(save)):
            with self._lock:
                self._saves.popleft()
            self.pool.release_held_blocks(save.blocks)
        now = time.perf_counter()
        self._next_slice = now + (now - t0) * (1 / SAVE_SHARE - 1)
        return True

    def _guarded(self, save: _Save, work: Callable[[], Any]) -> Any:
        """A save that fails is given up. The requests go on."""
        try:
            return work()
        except Exception as exc:
            save.dead = True
            self.errors += 1
            print(f"[ttmx.prefix] a prefix of {save.cut} tokens was not saved: {exc!r}", file=sys.stderr, flush=True)
            return True

    def _advance(self, save: _Save) -> bool:
        """One slice of a save. Returns whether it is complete."""
        if save.state_reads:
            save.state.append(save.state_reads.popleft()())
            return False
        size = self.pool.block_size
        if save.kv_reads is None:  # only now, because the save before this one may have brought some segments
            save.segments = [Segment(a, b, []) for a, b in self.store.missing(save.tenant, save.tokens, save.cut)]
            save.kv_reads = deque(
                (s, i) for s in save.segments for i in range(self.adapter.kv_parts((s.end - s.start) // size)))
        if save.kv_reads:
            segment, part = save.kv_reads.popleft()
            first = segment.start // size
            segment.kv.append(self.adapter.read_kv(first, save.blocks[first : segment.end // size], part))
        if save.kv_reads:
            return False
        with self._lock:
            if not save.dead:
                self.store.put(save.tenant, save.tokens, save.cut, save.segments, save.state)
        return True

    def evict_tenant(self, tenant: str) -> int:
        """Forget a tenant's prefixes, also those that are being saved. Returns how many there were."""
        with self._lock:
            unfinished = [s for s in self._saves if s.tenant == tenant and not s.dead]
            for save in unfinished:
                save.dead = True
            return len(unfinished) + self.store.evict_tenant(tenant)

    def stats(self) -> Dict[str, Any]:
        return {**self.store.stats(), "saving": len(self._saves), "errors": self.errors}
