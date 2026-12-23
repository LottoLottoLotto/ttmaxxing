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

def verify_measured_kv_pool_bytes(
    measured_bytes: int,
    planned_bytes: int,
    *,
    max_rel_err: float = 0.01,
) -> float:
    """Assert measured device DRAM drop for KV pool allocation matches planned bytes within max_rel_err."""
    rel_err = abs(int(measured_bytes) - int(planned_bytes)) / max(int(planned_bytes), 1)
    if rel_err > float(max_rel_err):
        raise RuntimeError(
            f"KV pool DRAM mismatch > {max_rel_err * 100:.1f}%: measured={measured_bytes} B vs "
            f"planned={planned_bytes} B (rel_err={rel_err * 100:.2f}%)"
        )
    return float(rel_err)


def size_kv_pool_from_free_dram(
    free_dram_bytes: int,
    bytes_per_block: int,
    max_seq_len: int,
    *,
    block_size: int = 64,
    reserve_bytes: int = 0,
    max_blocks_cap: Optional[int] = None,
    scratch_bytes_per_block: int = 0,
) -> Dict[str, object]:
    """Model-free startup KV pool sizing & validation from live per-chip free DRAM.

    Computes the maximum usable KV blocks (excluding sentinel block 0) that fit in
    `free_dram_bytes - reserve_bytes` (`scratch_bytes_per_block` more must stay free per block), optionally capped by `max_blocks_cap` (e.g. --kv-pool-blocks).
    Raises RuntimeError loudly if:
      - one `max_seq_len` request cannot fit in the resulting pool, OR
      - `max_blocks_cap` explicitly exceeds what live free DRAM can hold.
    """
    if int(bytes_per_block) <= 0:
        raise ValueError(f"bytes_per_block must be > 0, got {bytes_per_block}")
    min_needed = max(1, (int(max_seq_len) + int(block_size) - 1) // int(block_size))
    usable_bytes = int(free_dram_bytes) - int(reserve_bytes)
    full_bytes_per_block = int(bytes_per_block) + int(scratch_bytes_per_block)
    max_fit_blocks = max(0, (usable_bytes // full_bytes_per_block) - 1)  # -1 for sentinel block 0
    if max_blocks_cap is not None:
        cap = int(max_blocks_cap)
        if cap > max_fit_blocks:
            need_b = (cap + 1) * full_bytes_per_block
            raise RuntimeError(
                f"Startup KV pool DRAM check failed: requested pool_blocks={cap} "
                f"requires {need_b / (1024 ** 3):.3f} GiB/chip > available "
                f"{max(0, usable_bytes) / (1024 ** 3):.3f} GiB/chip "
                f"(free={free_dram_bytes / (1024 ** 3):.3f} GiB, reserve={reserve_bytes / (1024 ** 3):.3f} GiB, "
                f"max_fit_blocks={max_fit_blocks})."
            )
        chosen = cap
    else:
        chosen = max_fit_blocks
    if chosen < min_needed:
        raise RuntimeError(
            f"Startup KV pool DRAM check failed: pool_blocks={chosen} ({chosen * int(block_size)} tokens) "
            f"< required {min_needed} blocks for max_seq_len={max_seq_len} "
            f"(free={free_dram_bytes / (1024 ** 3):.3f} GiB, reserve={reserve_bytes / (1024 ** 3):.3f} GiB, "
            f"max_fit_blocks={max_fit_blocks})."
        )
    need_b = (chosen + 1) * int(bytes_per_block)
    return {
        "pool_blocks": int(chosen),
        "pool_tokens": int(chosen) * int(block_size),
        "max_fit_blocks": int(max_fit_blocks),
        "max_seq_len": int(max_seq_len),
        "free_dram_gib_per_chip": round(int(free_dram_bytes) / (1024 ** 3), 3),
        "reserve_gib_per_chip": round(int(reserve_bytes) / (1024 ** 3), 3),
        "kv_pool_gib_per_chip": round(need_b / (1024 ** 3), 3),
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
