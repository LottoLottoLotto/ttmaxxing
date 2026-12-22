# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Tenant-isolated KV block pool with always-on ownership assertions.

Block 0 is permanently reserved as a null/padding sentinel (never allocated to any request).
Every allocated block tracks (owner_tenant_id, ref_count, epoch) so cross-tenant reads/writes
and stale block-table tails fail loudly before touching device memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

# Measured D2 per-chip DRAM constants (4x Blackhole p300c, 31.742 GiB allocatable after 128 MiB trace):
# 8 DSA layers x 64 tokens/block x (256 K + 256 V + 64 idx_K) x 2 B (BF16) = 589,824 B/block.
KV_BYTES_PER_BLOCK_NEMOCHONK: int = 8 * 64 * (256 + 256 + 64) * 2  # 589,824 B (576 KiB)
# Available per-chip DRAM for shared DSA K/V/idx_K pool after weights + 8-slot GDP + 262K MTP KV + C=4096 scratch:
DRAM_KV_BUDGET_BYTES: Dict[str, int] = {
    "bfp8": int(4.74 * (1024 ** 3)),     # 4.74 GiB/chip free on BFP8+GPTQ default
    "release": int(3.01 * (1024 ** 3)),  # 3.01 GiB/chip free on BF16 release
}
DEFAULT_KV_POOL_BLOCKS: Dict[str, int] = {
    "bfp8": 6144,     # 393,216 tokens (3.46 GiB/chip): 1x 250K + 7x 20K simultaneously
    "release": 4608,  # 294,912 tokens (2.59 GiB/chip): 1x 250K + 7x 6.4K simultaneously
}


def default_kv_pool_blocks(precision: str, max_seq_len: int, *, block_size: int = 64) -> int:
    """Return the default shared KV pool block count for `precision` and `max_seq_len`."""
    prec = (precision or "bfp8").strip().lower()
    min_needed = max(1, (int(max_seq_len) + block_size - 1) // block_size)
    base = DEFAULT_KV_POOL_BLOCKS.get(prec, DEFAULT_KV_POOL_BLOCKS["bfp8"])
    return max(base, min_needed)


def validate_kv_pool_budget(
    precision: str,
    pool_blocks: int,
    max_seq_len: int,
    *,
    block_size: int = 64,
    bytes_per_block: int = KV_BYTES_PER_BLOCK_NEMOCHONK,
    budget_bytes_override: Optional[int] = None,
) -> Dict[str, object]:
    """Startup memory check: verify shared KV pool fits per-chip DRAM AND can hold 1 max_seq_len request.

    Raises RuntimeError loudly on any violation so OOM or silent truncation never occurs at serve time.
    """
    prec = (precision or "bfp8").strip().lower()
    min_needed = max(1, (int(max_seq_len) + block_size - 1) // block_size)
    if int(pool_blocks) < min_needed:
        raise RuntimeError(
            f"Startup KV pool check failed: pool_blocks={pool_blocks} ({pool_blocks * block_size} tokens) "
            f"< required {min_needed} blocks for max_seq_len={max_seq_len}."
        )
    budget_b = int(budget_bytes_override) if budget_bytes_override is not None else DRAM_KV_BUDGET_BYTES.get(prec, DRAM_KV_BUDGET_BYTES["bfp8"])
    need_b = (int(pool_blocks) + 1) * int(bytes_per_block)  # +1 for sentinel block 0
    if need_b > budget_b:
        max_safe = max(0, (budget_b // int(bytes_per_block)) - 1)
        raise RuntimeError(
            f"Startup KV pool DRAM check failed for precision={prec!r}: "
            f"pool_blocks={pool_blocks} requires {need_b / (1024 ** 3):.2f} GiB/chip "
            f"> measured free budget {budget_b / (1024 ** 3):.2f} GiB/chip "
            f"(max safe pool_blocks={max_safe} = {max_safe * block_size} tokens)."
        )
    return {
        "precision": prec,
        "pool_blocks": int(pool_blocks),
        "pool_tokens": int(pool_blocks) * block_size,
        "max_seq_len": int(max_seq_len),
        "kv_pool_gib_per_chip": round(need_b / (1024 ** 3), 3),
        "dram_budget_gib_per_chip": round(budget_b / (1024 ** 3), 3),
    }


def coalesce_block_runs(block_ids: Sequence[int]) -> List[Tuple[int, int]]:
    """Coalesce a sequence of physical block IDs into maximal contiguous runs (start_block, count).

    Preserves logical order so callers can map logical slices to physical runs without reordering.
    Raises ValueError on sentinel/invalid block IDs (<= 0) so logical blocks can never silently shift.
    """
    runs: List[Tuple[int, int]] = []
    for raw in block_ids:
        bid = int(raw)
        if bid <= 0:
            raise ValueError(f"invalid/sentinel block_id={bid} in coalesce_block_runs")
        if runs and runs[-1][0] + runs[-1][1] == bid:
            runs[-1] = (runs[-1][0], runs[-1][1] + 1)
        else:
            runs.append((bid, 1))
    return runs


@dataclass
class _BlockMeta:
    owner_tenant: Optional[str] = None
    owner_req: Optional[str] = None
    ref_count: int = 0
    epoch: int = 0
    read_only_shared: bool = False


class KVBlockPool:
    def __init__(self, num_blocks: int, block_size: int = 64, assert_ownership: bool = True) -> None:
        if num_blocks < 2:
            raise ValueError("num_blocks must be >= 2 (block 0 is reserved sentinel)")
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.assert_ownership = bool(assert_ownership)
        self._meta: List[_BlockMeta] = [_BlockMeta() for _ in range(self.num_blocks)]
        # Block 0 is reserved sentinel; allocatable pool is 1..num_blocks-1
        self._free: List[int] = list(range(self.num_blocks - 1, 0, -1))
        self._active_mutable: Dict[int, str] = {}  # block_id -> req_id

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    def epoch_of(self, block_id: int) -> int:
        return self._meta[block_id].epoch

    def alloc_blocks(self, count: int, tenant_id: str, req_id: str) -> List[int]:
        """Allocate `count` blocks, preferring a contiguous physical run when available.

        Contiguous runs keep prefill KV writes/reads zero-copy (1 launch); falls back cleanly
        to ascending non-contiguous blocks when the free list is fragmented.
        """
        if count <= 0:
            return []
        if len(self._free) < count:
            raise RuntimeError(f"KVBlockPool OOM: requested {count}, free {len(self._free)}")
        # Sort ascending to find the lowest contiguous run of length `count` (first-fit)
        self._free.sort()
        chosen: Optional[List[int]] = None
        if count == 1:
            chosen = [self._free.pop(0)]
        else:
            run_start = 0
            for i in range(1, len(self._free)):
                if self._free[i] != self._free[i - 1] + 1:
                    run_start = i
                if i - run_start + 1 >= count:
                    chosen = self._free[run_start : run_start + count]
                    del self._free[run_start : run_start + count]
                    break
            if chosen is None:
                # Fragmented fallback: take lowest `count` blocks in ascending order
                chosen = self._free[:count]
                del self._free[:count]
        out: List[int] = []
        for bid in chosen:
            m = self._meta[bid]
            m.owner_tenant = tenant_id
            m.owner_req = req_id
            m.ref_count = 1
            m.epoch += 1
            m.read_only_shared = False
            self._active_mutable[bid] = req_id
            out.append(bid)
        return out

    def assert_can_write(self, block_id: int, tenant_id: str, req_id: str) -> None:
        """Always-on write ownership assertion: refuses sentinel 0, read-only shared, or foreign blocks."""
        if not self.assert_ownership:
            return
        if block_id <= 0 or block_id >= self.num_blocks:
            raise AssertionError(f"KV write violation: invalid/sentinel block_id={block_id} by req={req_id}")
        m = self._meta[block_id]
        if m.read_only_shared:
            raise AssertionError(f"KV write violation: req={req_id} attempted write to read-only shared block {block_id}")
        if m.owner_tenant != tenant_id or self._active_mutable.get(block_id) != req_id:
            raise AssertionError(
                f"KV write ownership violation: req={req_id} (tenant={tenant_id}) cannot write block {block_id} "
                f"(owner_tenant={m.owner_tenant}, active_req={self._active_mutable.get(block_id)})"
            )

    def pin_shared_blocks(self, block_ids: Sequence[int], expected_epochs: Sequence[int], tenant_id: str) -> bool:
        """Verify epochs and tenant ownership; increment ref_count for read-only prefix sharing."""
        if len(block_ids) != len(expected_epochs):
            return False
        for bid, ep in zip(block_ids, expected_epochs):
            if bid <= 0 or bid >= self.num_blocks:
                return False
            m = self._meta[bid]
            if m.owner_tenant != tenant_id or m.epoch != ep:
                return False
            if bid in self._active_mutable:
                return False
        for bid in block_ids:
            m = self._meta[bid]
            m.ref_count += 1
            m.read_only_shared = True
            if bid in self._free:
                self._free.remove(bid)
        return True

    def mark_blocks_readonly(self, block_ids: Sequence[int], req_id: str) -> None:
        """Transition completed prefix blocks from mutable to read-only (snapshot-eligible)."""
        for bid in block_ids:
            if self._active_mutable.get(bid) == req_id:
                del self._active_mutable[bid]
            self._meta[bid].read_only_shared = True

    def release_blocks(self, block_ids: Sequence[int], req_id: str) -> None:
        for bid in block_ids:
            if bid <= 0 or bid >= self.num_blocks:
                continue
            m = self._meta[bid]
            # Never decrement a mutable block owned by a different active request
            # (protects other clients if req.block_ids was corrupted with a foreign block).
            active_owner = self._active_mutable.get(bid)
            if active_owner is not None and active_owner != req_id:
                continue
            if not m.read_only_shared and m.owner_req is not None and m.owner_req != req_id:
                continue
            if active_owner == req_id:
                del self._active_mutable[bid]
            if m.ref_count > 0:
                m.ref_count -= 1
            if m.ref_count == 0:
                # Keep owner_tenant/epoch intact for idle prefix reuse until overwritten or evicted
                if bid not in self._free:
                    self._free.append(bid)

    def release_req_mutable_blocks(self, req_id: str) -> None:
        """Reclaim any mutable blocks still owned by req_id (prevents leaks if block_ids was corrupted)."""
        owned = [bid for bid, owner in list(self._active_mutable.items()) if owner == req_id]
        if owned:
            self.release_blocks(owned, req_id)

    def evict_tenant(self, tenant_id: str) -> int:
        """Scrub all idle blocks belonging to tenant_id (bumps epoch, clears owner)."""
        scrubbed = 0
        for bid in range(1, self.num_blocks):
            m = self._meta[bid]
            if m.owner_tenant == tenant_id and m.ref_count == 0 and bid not in self._active_mutable:
                m.owner_tenant = None
                m.owner_req = None
                m.epoch += 1
                m.read_only_shared = False
                scrubbed += 1
        return scrubbed

    def pad_block_table(self, block_ids: Sequence[int], max_blocks: int) -> Tuple[int, ...]:
        """Zero-initialised tail padding (sentinel block 0) so stale tails never touch live blocks."""
        n = len(block_ids)
        if n > max_blocks:
            raise ValueError(f"block_ids len {n} > max_blocks {max_blocks}")
        return tuple(block_ids) + (0,) * (max_blocks - n)

    def assert_valid_step(
        self,
        req_blocks: Dict[str, Tuple[str, Sequence[int], int]],
    ) -> None:
        """Verify every active request's blocks belong to its tenant and mutable blocks are disjoint.

        req_blocks: req_id -> (tenant_id, block_table, num_active_blocks)
        """
        if not self.assert_ownership:
            return
        seen_mutable: Set[int] = set()
        for req_id, (tenant_id, table, n_active) in req_blocks.items():
            for idx, bid in enumerate(table):
                if idx >= n_active:
                    if bid != 0:
                        raise AssertionError(
                            f"KV ownership violation: req={req_id} stale non-zero tail block {bid} at idx={idx}"
                        )
                    continue
                if bid <= 0 or bid >= self.num_blocks:
                    raise AssertionError(f"KV ownership violation: req={req_id} invalid block_id={bid}")
                m = self._meta[bid]
                if m.owner_tenant != tenant_id:
                    raise AssertionError(
                        f"KV tenant isolation violation: req={req_id} tenant={tenant_id} "
                        f"touched block {bid} owned by {m.owner_tenant}"
                    )
                if m.ref_count <= 0:
                    raise AssertionError(f"KV use-after-free: req={req_id} block={bid} ref_count={m.ref_count}")
                if not m.read_only_shared:
                    if bid in seen_mutable:
                        raise AssertionError(f"KV mutable aliasing: block {bid} used by two active requests")
                    seen_mutable.add(bid)
