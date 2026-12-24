# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""DRAM Trace Scratch Arena + Exact Live-at-Yield Disjointness Guard (B7).

Allows batched decode traces to stay alive during concurrent prefill WITHOUT requiring
allocation-free prefill:
  1. Reserves a bottom-up DRAM arena of size `S_dram`, records its per-chip `[lo, hi)`
     span, frees it, and captures the decode trace inside `ttnn.graph.begin_graph_capture`.
  2. Extracts the REAL DRAM and L1 allocations made during capture (per-bank DRAM span;
     excluding the top trace command-buffer region) and FAILS capture if any DRAM scratch
     allocation landed outside `[arena_lo, arena_hi)` (e.g. in an older fragmentation hole).
  3. Immediately re-allocates a DRAM placeholder covering `[arena_lo, arena_hi)` while
     the trace lives, so subsequent prefill allocations cannot land on trace scratch.
  4. At every prefill yield point, verifies EVERY live-at-yield tensor on ALL chips
     against the REAL recorded trace scratch ranges, and verifies L1 live delta == 0.
"""
from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ttmx.core.scheduler import compute_yield_policy  # noqa: F401 (re-exported)


def corruptible_allocation_scope(mesh_device: Any, ttnn_mod: Any = None):
    """Enter `ttnn.tools.trace_allocation_tracker.corruptible_allocation_scope(mesh_device)` when available."""
    if ttnn_mod is None:
        try:
            import ttnn as _ttnn
            ttnn_mod = _ttnn
        except ImportError:
            return contextlib.nullcontext()
    tools = getattr(ttnn_mod, "tools", None)
    tracker = getattr(tools, "trace_allocation_tracker", None) if tools is not None else None
    fn = getattr(tracker, "corruptible_allocation_scope", None) if tracker is not None else None
    return fn(mesh_device) if fn is not None else contextlib.nullcontext()


@dataclass
class CapturedArenaEntry:
    """Recorded real scratch ranges + held DRAM placeholder + capture-time memory baselines."""

    trace_name: str
    arena_ranges_per_chip: List[Tuple[int, int]]  # [(lo, size_per_bank), ...]
    dram_scratch_ranges: List[Tuple[int, int]]    # Real recorded [(addr, size_per_bank), ...]
    l1_scratch_ranges: List[Tuple[int, int]]      # Real recorded [(addr, size), ...]
    placeholder: Any                              # Held device tensor covering arena
    capture_dram_per_bank: int = 0                # DRAM bytes/bank allocated at END of capture (incl. placeholder)
    capture_l1_per_bank: int = 0                  # L1 bytes/bank allocated at END of capture
    capture_buffers: int = 0                      # DRAM buffers on a chip at END of capture, without the arena's own


# `buffer_type` in graph nodes (tt::tt_metal::BufferType). Trace command buffers are also reported as type "DRAM".
_BUFFER_TYPE_DRAM = 0


def _graph_buffer(node: Dict[str, Any]) -> Optional[Tuple[str, int, int]]:
    """(kind, address, size) of a `buffer_allocate` node, kind "DRAM" (size per bank) or "L1".

    None for trace command buffers: they live in the reserved trace region, not where tensors are allocated. They are
    told apart by their buffer type. An address limit cannot do that: with a full KV pool, tensors reach up to the
    trace region, and a limit below it hides the scratch it is supposed to show.
    """
    p = node["params"]
    if p["type"] == "L1":
        return "L1", int(p["address"]), int(p["size"])
    if int(p["buffer_type"]) != _BUFFER_TYPE_DRAM:
        return None
    return "DRAM", int(p["address"]), int(p["max_size_per_bank"])


def extract_graph_allocs(trace_json: Any) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Parse `ttnn.graph.end_graph_capture()` into `(dram_ranges, l1_ranges)`."""
    nodes = json.loads(trace_json) if isinstance(trace_json, str) else trace_json
    found = [_graph_buffer(n) for n in nodes if n.get("node_type") == "buffer_allocate"]
    return tuple([(addr, size) for kind, addr, size in filter(None, found) if kind == want] for want in ("DRAM", "L1"))


def get_dram_allocated_per_bank(mesh_device: Any, *, ttnn_mod: Any = None) -> int:
    """Return current DRAM bytes allocated per bank from `ttnn.device.get_memory_view`."""
    if ttnn_mod is None:
        import ttnn as _ttnn
        ttnn_mod = _ttnn
    mv_d = ttnn_mod.device.get_memory_view(mesh_device, ttnn_mod.BufferType.DRAM)
    return int(mv_d.total_bytes_allocated_per_bank)


def get_l1_allocated_per_bank(mesh_device: Any, *, ttnn_mod: Any = None) -> int:
    """Return current L1 bytes allocated per bank from `ttnn.device.get_memory_view`."""
    if ttnn_mod is None:
        import ttnn as _ttnn
        ttnn_mod = _ttnn
    mv_l1 = ttnn_mod.device.get_memory_view(mesh_device, ttnn_mod.BufferType.L1)
    return int(mv_l1.total_bytes_allocated_per_bank)


def dram_buffers(mesh_device: Any, *, ttnn_mod: Any) -> List[Tuple[int, int]]:
    """[(address, bytes per bank), ...] of every DRAM buffer that the allocator of the mesh holds, at the same place on each
    chip and whoever owns it: tensors, and the binaries of the programs in the program cache, which no tensor shows. 20 ms."""
    return [(int(b.address), int(b.max_size_per_bank)) for b in ttnn_mod._ttnn.reports.get_buffers([mesh_device])
            if b.buffer_type == ttnn_mod.BufferType.DRAM]


class PrefillMemoryError(RuntimeError):
    """The programs compiled for this request took more DRAM than is set aside for them, or it left more behind than they
    explain. It is accounted for, so that the requests after it go on."""


def tensor_dram_ranges_per_chip(t: Any, *, num_dram_banks: int = 8, ttnn_mod: Any = None) -> List[Tuple[int, int]]:
    """Return `[(addr, per_bank_size), ...]` across ALL chips holding shards/replicas of `t`.

    NEVER swallows `get_device_tensors` errors (silently falling back to 1 chip would hide
    overlaps on chips 1..N-1).
    """
    if ttnn_mod is not None and hasattr(ttnn_mod, "get_device_tensors"):
        devs = list(ttnn_mod.get_device_tensors(t))
        if not devs:
            raise RuntimeError("HARD GUARD: ttnn.get_device_tensors() returned empty list")
    else:
        devs = [t]
    out: List[Tuple[int, int]] = []
    for d in devs:
        addr = int(d.buffer_address())
        n_pages = int(d.buffer_num_pages())
        page_sz = int(d.buffer_aligned_page_size())
        per_bank_pages = (n_pages + num_dram_banks - 1) // num_dram_banks
        out.append((addr, per_bank_pages * page_sz))
    return out


def ranges_overlap(a0: int, a_sz: int, b0: int, b_sz: int) -> bool:
    return (a0 < b0 + b_sz) and (b0 < a0 + a_sz)


class TraceScratchArena:
    """Manages DRAM scratch arenas + real captured range guards for live batched decode traces."""

    def __init__(
        self,
        mesh_device: Any,
        *,
        arena_shape: Tuple[int, int, int, int] = (1, 1, 4096, 4096),  # 32 MiB BF16 = 4 MiB/bank
        num_dram_banks: int = 8,
        ttnn_mod: Any = None,
        strict_accounting: bool = False,
    ) -> None:
        self.md = mesh_device
        self.arena_shape = tuple(arena_shape)
        self.num_dram_banks = int(num_dram_banks)
        if ttnn_mod is None:
            import ttnn as _ttnn
            ttnn_mod = _ttnn
        self._ttnn = ttnn_mod
        self.strict_accounting = bool(strict_accounting)
        self.entries: Dict[str, CapturedArenaEntry] = {}
        self._hole_plugs: List[Tuple[Any, int]] = []  # [(tensor, bytes_per_bank), ...]
        self._holes_sealed: bool = False
        self._shared_placeholder: Any = None
        self._shared_arena_per_chip: Optional[List[Tuple[int, int]]] = None
        self._verified_shapes: Dict[str, set] = {}
        self._capture_timings_ms: Dict[str, Dict[str, float]] = {}
        self._mem_view_calls: int = 0
        self._mem_view_ns: int = 0
        # Option 1 Rule 2: track persistent DRAM allocated by newly compiled programs (kernel
        # binaries / cached tables) outside the held arena, with a hard bound per chip.
        self._prog_cache_persistent_dram_per_bank: int = 0
        self._prog_cache_dram_bound_per_bank: int = int(32 * 1024 * 1024) // max(1, int(self.num_dram_banks))
        self._prog_cache_buffers: int = 0
        self._prog_cache_dram_events: int = 0
        self._prog_cache_max_single_delta_per_bank: int = 0

    def arena_protected_trace_names(self) -> List[str]:
        """Return trace names whose arena placeholder is currently held."""
        return sorted(name for name, e in self.entries.items() if e.placeholder is not None)

    def _arena_owned_dram_per_bank(self) -> int:
        total = sum(bpb for _, bpb in self._hole_plugs)
        seen_ph_ids = set()
        if self._shared_placeholder is not None and self._shared_arena_per_chip:
            seen_ph_ids.add(id(self._shared_placeholder))
            total += int(self._shared_arena_per_chip[0][1])
        for e in self.entries.values():
            if e.placeholder is not None and id(e.placeholder) not in seen_ph_ids and e.arena_ranges_per_chip:
                seen_ph_ids.add(id(e.placeholder))
                total += int(e.arena_ranges_per_chip[0][1])
        return total

    def _count_buffers(self) -> int:
        """DRAM buffers on the first chip, without the arena's own."""
        own = len(self._hole_plugs) + len({id(e.placeholder) for e in self.entries.values() if e.placeholder is not None} |
                                          ({id(self._shared_placeholder)} if self._shared_placeholder is not None else set()))
        return len(dram_buffers(self.md, ttnn_mod=self._ttnn)) - own

    def _check_new_programs(self, trace_name: str, entry: CapturedArenaEntry, new_programs: int, listed: int) -> str:
        """What new programs hold in DRAM must lie where no trace writes. Returns what is wrong with its amount, or "".

        tt-metal tells neither how much an entry of the program cache holds nor whom a buffer belongs to. But an entry has
        at most one buffer, for its binaries, so if there are more new buffers than that, something was not freed.
        """
        scratch = [r for e in self.entries.values() for r in e.dram_scratch_ranges]
        low, high = min(a for a, _ in scratch), max(a + n for a, n in scratch)
        for address, size in dram_buffers(self.md, ttnn_mod=self._ttnn):
            if (address, size) not in entry.arena_ranges_per_chip and ranges_overlap(address, size, low, high - low):
                raise RuntimeError(
                    f"HARD GUARD ({trace_name}): a DRAM buffer [{address:#x}, {address + size:#x}) lies in the scratch of the traces "
                    f"[{low:#x}, {high:#x})!")
        total = self._count_buffers() - entry.capture_buffers - listed
        extra, self._prog_cache_buffers = total - self._prog_cache_buffers, total
        return "" if extra <= new_programs else f"{extra} unlisted DRAM buffers since the last check, but only {new_programs} new programs, with one each"

    def account_for_programs(self, session: Any, check: Callable[[int], None]) -> None:
        """Run `check(number of new programs)`, one of the asserts below, and then let the traces go on with these programs:
        also if they took too much memory, which only the request that needed them has to pay for."""
        new = session.prog_cache_grew()
        try:
            check(new)
        except PrefillMemoryError:
            session.acknowledge_verified_prefill_programs(arena_protected_traces=self.arena_protected_trace_names())
            raise
        if new:
            session.acknowledge_verified_prefill_programs(arena_protected_traces=self.arena_protected_trace_names())

    def seal_dram_holes(self, *, rep_mapper: Any = None, max_plugs: int = 2048) -> Tuple[int, int]:
        """Plug pre-existing DRAM fragmentation holes below the arena frontier before trace capture.

        TT-Metal's DRAM allocator is bottom-up first-fit; small holes left behind by weight
        loading can attract tiny trace temporaries outside `[arena_lo, arena_hi)`. Sealing
        them with descending-size buffers keeps 100% of trace scratch strictly inside the arena.
        Returns `(num_plugs, total_bytes_per_bank_sealed)`.
        """
        probe_arena = self._alloc_arena_tensor(rep_mapper)
        frontier = min(lo for lo, _ in tensor_dram_ranges_per_chip(probe_arena, num_dram_banks=self.num_dram_banks, ttnn_mod=self._ttnn))
        probe_arena.deallocate(True)

        plug_specs = (
            (self.arena_shape, self._ttnn.TILE_LAYOUT),
            ((1, 1, 1024, 4096), self._ttnn.TILE_LAYOUT),
            ((1, 1, 256, 4096), self._ttnn.TILE_LAYOUT),
            ((1, 1, 64, 4096), self._ttnn.TILE_LAYOUT),
            ((1, 1, 32, 2048), self._ttnn.TILE_LAYOUT),
            ((1, 1, 32, 512), self._ttnn.TILE_LAYOUT),
            ((1, 1, 32, 256), self._ttnn.TILE_LAYOUT),
            ((1, 1, 8, 512), self._ttnn.ROW_MAJOR_LAYOUT),
            ((1, 1, 8, 128), self._ttnn.ROW_MAJOR_LAYOUT),
            ((1, 1, 8, 32), self._ttnn.ROW_MAJOR_LAYOUT),
        )
        n_plugs = 0
        total_bpb = 0
        for shape, layout in plug_specs:
            while len(self._hole_plugs) < max_plugs:
                if hasattr(self._ttnn, "zeros"):
                    t = self._ttnn.zeros(shape, dtype=self._ttnn.bfloat16, layout=layout, device=self.md)
                else:
                    kw: Dict[str, Any] = {"device": self.md, "dtype": self._ttnn.bfloat16, "layout": layout}
                    if rep_mapper is not None:
                        kw["mesh_mapper"] = rep_mapper
                    t = self._ttnn.from_torch(torch.zeros(shape, dtype=torch.bfloat16), **kw)
                ranges = tensor_dram_ranges_per_chip(t, num_dram_banks=self.num_dram_banks, ttnn_mod=self._ttnn)
                if min(lo for lo, _ in ranges) < frontier:
                    self._hole_plugs.append((t, int(ranges[0][1])))
                    n_plugs += 1
                    total_bpb += ranges[0][1]
                else:
                    t.deallocate(True)
                    break
        return n_plugs, total_bpb

    def release_hole_plugs(self) -> None:
        for t, _ in self._hole_plugs:
            t.deallocate(True)
        self._hole_plugs.clear()

    def _alloc_arena_tensor(self, rep_mapper: Any) -> Any:
        # Use ttnn.zeros directly on device (zero temporary ROW_MAJOR staging buffer, so no
        # hole is left underneath the arena!). Fall back to from_torch for CPU fake ttnn.
        if hasattr(self._ttnn, "zeros"):
            return self._ttnn.zeros(
                self.arena_shape,
                dtype=self._ttnn.bfloat16,
                layout=self._ttnn.TILE_LAYOUT,
                device=self.md,
            )
        kw: Dict[str, Any] = {
            "device": self.md,
            "dtype": self._ttnn.bfloat16,
            "layout": self._ttnn.TILE_LAYOUT,
        }
        if rep_mapper is not None:
            kw["mesh_mapper"] = rep_mapper
        return self._ttnn.from_torch(torch.zeros(self.arena_shape, dtype=torch.bfloat16), **kw)

    @staticmethod
    def _check_scratch(
        trace_name: str,
        dram_ranges: Sequence[Tuple[int, int]],
        arena_per_chip: Sequence[Tuple[int, int]],
        release_on_fail: Optional[Callable[[], None]],
    ) -> None:
        """Fail the capture unless the trace's DRAM scratch was recorded and lies inside the arena on every chip.

        A decode graph always allocates DRAM. If nothing was recorded, every later check against the recorded ranges
        would pass without having checked anything.
        """
        problem = ""
        if not arena_per_chip:
            problem = "the arena covers 0 chips"
        elif not dram_ranges:
            problem = "no DRAM scratch was recorded"
        else:
            top = max(s0 + size for s0, size in dram_ranges)
            for chip_i, (lo, size) in enumerate(arena_per_chip):
                outside = [(s0, n) for s0, n in dram_ranges if s0 < lo or s0 + n > lo + size]
                if outside:
                    s0, n = outside[0]
                    problem = (
                        f"chip={chip_i}: {len(outside)} of {len(dram_ranges)} recorded DRAM scratch buffers landed "
                        f"outside arena [{lo:#x}, {lo + size:#x}), first [{s0:#x}, {s0 + n:#x}); "
                        f"the scratch ends {top - lo} B/bank after the arena starts, the arena has {size} B/bank"
                    )
                    break
        if problem:
            if release_on_fail is not None:
                release_on_fail()
            raise RuntimeError(f"CAPTURE FAIL ({trace_name}): {problem}!")

    def _ranges_on_every_chip(self, trace_name: str, name: str, t: Any, chips: int) -> List[Tuple[int, int]]:
        per_chip = tensor_dram_ranges_per_chip(t, num_dram_banks=self.num_dram_banks, ttnn_mod=self._ttnn)
        if len(per_chip) != chips:
            raise RuntimeError(
                f"HARD GUARD ({trace_name}): tensor '{name}' was found on {len(per_chip)} chips, the arena on {chips}!"
            )
        return per_chip

    def capture_with_arena(
        self,
        trace_name: str,
        capture_fn: Callable[[], None],
        *,
        rep_mapper: Any = None,
        release_on_fail: Optional[Callable[[], None]] = None,
    ) -> CapturedArenaEntry:
        """Seal pre-existing holes -> reserve DRAM arena -> free -> capture with graph recording
        -> verify strict containment -> lock placeholder -> record capture-time DRAM & L1 baselines."""
        t_all0 = time.perf_counter()
        t_seal0 = time.perf_counter()
        if hasattr(self._ttnn, "ROW_MAJOR_LAYOUT") and hasattr(self._ttnn, "zeros"):
            with corruptible_allocation_scope(self.md, self._ttnn):
                self.seal_dram_holes(rep_mapper=rep_mapper)
        seal_ms = (time.perf_counter() - t_seal0) * 1000.0
        arena = self._alloc_arena_tensor(rep_mapper)
        arena_per_chip = tensor_dram_ranges_per_chip(arena, num_dram_banks=self.num_dram_banks, ttnn_mod=self._ttnn)
        arena.deallocate(True)

        t_cap0 = time.perf_counter()
        self._ttnn.graph.begin_graph_capture(self._ttnn.graph.RunMode.NORMAL)
        try:
            capture_fn()
        finally:
            g_nodes = self._ttnn.graph.end_graph_capture()
        cap_ms = (time.perf_counter() - t_cap0) * 1000.0

        dram_ranges, l1_ranges = extract_graph_allocs(g_nodes)

        # Condition 1: fail capture if ANY recorded DRAM scratch allocation landed outside the arena!
        self._check_scratch(trace_name, dram_ranges, arena_per_chip, release_on_fail)

        t_ph0 = time.perf_counter()
        with corruptible_allocation_scope(self.md, self._ttnn):
            placeholder = self._alloc_arena_tensor(rep_mapper)
        ph_ms = (time.perf_counter() - t_ph0) * 1000.0
        ph_per_chip = tensor_dram_ranges_per_chip(placeholder, num_dram_banks=self.num_dram_banks, ttnn_mod=self._ttnn)
        if ph_per_chip != arena_per_chip:
            placeholder.deallocate(True)
            if release_on_fail is not None:
                release_on_fail()
            raise RuntimeError(
                f"CAPTURE FAIL ({trace_name}): placeholder ranges {ph_per_chip} != arena {arena_per_chip}!"
            )

        cap_dram = get_dram_allocated_per_bank(self.md, ttnn_mod=self._ttnn)
        cap_l1 = get_l1_allocated_per_bank(self.md, ttnn_mod=self._ttnn)
        entry = CapturedArenaEntry(
            trace_name=trace_name,
            arena_ranges_per_chip=arena_per_chip,
            dram_scratch_ranges=dram_ranges,
            l1_scratch_ranges=l1_ranges,
            placeholder=placeholder,
            capture_dram_per_bank=cap_dram,
            capture_l1_per_bank=cap_l1,
        )
        self.entries[trace_name] = entry
        # Redo first-yield-per-shape accounting after any capture/recapture!
        self._verified_shapes[trace_name] = set()
        self._capture_timings_ms[trace_name] = {
            "seal_ms": round(seal_ms, 2),
            "capture_graph_ms": round(cap_ms, 2),
            "placeholder_ms": round(ph_ms, 2),
            "total_ms": round((time.perf_counter() - t_all0) * 1000.0, 2),
        }
        entry.capture_buffers = self._count_buffers()
        # Store baseline excluding arena-owned placeholders & hole plugs so capturing/releasing
        # a sibling trace bucket (e.g. B=8 alongside B=4) never skews DRAM accounting.
        entry.capture_dram_per_bank = cap_dram - self._arena_owned_dram_per_bank()
        return entry

    def capture_batch_into_shared_arena(
        self,
        capture_items: Sequence[Tuple[str, Callable[[], None], Optional[Callable[[], None]]]],
        *,
        rep_mapper: Any = None,
    ) -> List[CapturedArenaEntry]:
        """Seal holes ONCE -> reserve ONE shared DRAM arena -> capture all traces back-to-back
        with no placeholder held and no prefill tensors alive -> verify every trace's real DRAM
        scratch lands strictly inside the shared arena -> lock ONE shared placeholder for server life."""
        if not capture_items:
            return []
        if self._shared_placeholder is not None:
            raise RuntimeError("capture_batch_into_shared_arena called while shared placeholder is already locked")

        t_seal0 = time.perf_counter()
        if not self._holes_sealed and hasattr(self._ttnn, "ROW_MAJOR_LAYOUT") and hasattr(self._ttnn, "zeros"):
            with corruptible_allocation_scope(self.md, self._ttnn):
                self.seal_dram_holes(rep_mapper=rep_mapper)
            self._holes_sealed = True
        seal_ms = (time.perf_counter() - t_seal0) * 1000.0

        arena = self._alloc_arena_tensor(rep_mapper)
        arena_per_chip = tensor_dram_ranges_per_chip(arena, num_dram_banks=self.num_dram_banks, ttnn_mod=self._ttnn)
        arena.deallocate(True)

        captured_meta: List[Tuple[str, List[Tuple[int, int]], List[Tuple[int, int]], float]] = []
        for idx, (trace_name, capture_fn, release_on_fail) in enumerate(capture_items):
            t_cap0 = time.perf_counter()
            self._ttnn.graph.begin_graph_capture(self._ttnn.graph.RunMode.NORMAL)
            try:
                capture_fn()
            finally:
                g_nodes = self._ttnn.graph.end_graph_capture()
            cap_ms = (time.perf_counter() - t_cap0) * 1000.0
            dram_ranges, l1_ranges = extract_graph_allocs(g_nodes)

            self._check_scratch(trace_name, dram_ranges, arena_per_chip, release_on_fail)
            captured_meta.append((trace_name, dram_ranges, l1_ranges, cap_ms))

        t_ph0 = time.perf_counter()
        with corruptible_allocation_scope(self.md, self._ttnn):
            shared_ph = self._alloc_arena_tensor(rep_mapper)
        ph_ms = (time.perf_counter() - t_ph0) * 1000.0
        ph_per_chip = tensor_dram_ranges_per_chip(shared_ph, num_dram_banks=self.num_dram_banks, ttnn_mod=self._ttnn)
        if ph_per_chip != arena_per_chip:
            shared_ph.deallocate(True)
            for _, _, rel_fn in capture_items:
                if rel_fn is not None:
                    rel_fn()
            raise RuntimeError(
                f"CAPTURE FAIL (shared_arena): placeholder ranges {ph_per_chip} != arena {arena_per_chip}!"
            )

        self._shared_placeholder = shared_ph
        self._shared_arena_per_chip = arena_per_chip
        cap_dram = get_dram_allocated_per_bank(self.md, ttnn_mod=self._ttnn)
        cap_l1 = get_l1_allocated_per_bank(self.md, ttnn_mod=self._ttnn)
        cap_dram_excl = cap_dram - self._arena_owned_dram_per_bank()
        cap_buffers = self._count_buffers()

        out_entries: List[CapturedArenaEntry] = []
        for idx, (trace_name, dram_ranges, l1_ranges, cap_ms) in enumerate(captured_meta):
            entry = CapturedArenaEntry(
                trace_name=trace_name,
                arena_ranges_per_chip=arena_per_chip,
                dram_scratch_ranges=dram_ranges,
                l1_scratch_ranges=l1_ranges,
                placeholder=shared_ph,
                capture_dram_per_bank=cap_dram_excl,
                capture_l1_per_bank=cap_l1,
                capture_buffers=cap_buffers,
            )
            self.entries[trace_name] = entry
            self._verified_shapes[trace_name] = set()
            self._capture_timings_ms[trace_name] = {
                "seal_ms": round(seal_ms if idx == 0 else 0.0, 2),
                "capture_graph_ms": round(cap_ms, 2),
                "placeholder_ms": round(ph_ms if idx == 0 else 0.0, 2),
                "total_ms": round(cap_ms + (seal_ms + ph_ms if idx == 0 else 0.0), 2),
            }
            out_entries.append(entry)
        return out_entries

    def assert_live_disjoint(
        self,
        trace_name: str,
        live_tensors_named: Sequence[Tuple[str, Any]],
    ) -> None:
        """Verify EVERY live-at-yield tensor on ALL chips is disjoint from REAL recorded trace scratch."""
        entry = self.entries.get(trace_name)
        if entry is None:
            raise RuntimeError(f"HARD GUARD: no arena entry recorded for live trace '{trace_name}'")
        for tname, t in live_tensors_named:
            if t is None:
                continue
            per_chip = self._ranges_on_every_chip(trace_name, tname, t, len(entry.arena_ranges_per_chip))
            for chip_i, (t0, t_sz) in enumerate(per_chip):
                for s0, s_sz in entry.dram_scratch_ranges:
                    if ranges_overlap(t0, t_sz, s0, s_sz):
                        raise RuntimeError(
                            f"HARD GUARD ({trace_name}, chip={chip_i}): live-at-yield tensor '{tname}' "
                            f"DRAM [{t0:#x}, {t0 + t_sz:#x}) overlaps recorded trace scratch "
                            f"[{s0:#x}, {s0 + s_sz:#x})!"
                        )

    def assert_live_ranges_disjoint(
        self,
        trace_name: str,
        live_dram_ranges: Sequence[Tuple[int, int]],
        *,
        label: str = "allocator_dump",
    ) -> None:
        """Verify raw DRAM `[(addr, size_per_bank), ...]` from a mechanical allocator dump are disjoint."""
        entry = self.entries.get(trace_name)
        if entry is None:
            raise RuntimeError(f"HARD GUARD: no arena entry recorded for live trace '{trace_name}'")
        for t0, t_sz in live_dram_ranges:
            for s0, s_sz in entry.dram_scratch_ranges:
                if ranges_overlap(t0, t_sz, s0, s_sz):
                    raise RuntimeError(
                        f"HARD GUARD ({trace_name}, {label}): live DRAM buffer "
                        f"[{t0:#x}, {t0 + t_sz:#x}) overlaps recorded trace scratch "
                        f"[{s0:#x}, {s0 + s_sz:#x})!"
                    )

    def assert_yield_accounting(
        self,
        trace_name: str,
        live_tensors_named: Sequence[Tuple[str, Any]],
        *,
        shape_key: Optional[Any] = None,
        force_mem_view: bool = False,
        prog_cache_grew: int = 0,
        extra_dram_ranges: Sequence[Tuple[int, int]] = (),
    ) -> None:
        """Complete live-list accounting + disjointness + capture-time L1 baseline guard.

        1. ALWAYS verifies EVERY listed live tensor on ALL chips (plus any `extra_dram_ranges`)
           is disjoint from REAL recorded trace scratch ranges (sub-ms, zero device sync).
        2. Runs mechanical `get_memory_view` DRAM & L1 accounting (~16.9 ms/call) when:
             - `force_mem_view` is True, OR
             - `self.strict_accounting` is True (gates), OR
             - `prog_cache_grew` is True (Option 1 Rule 2: ALWAYS check on program growth!), OR
             - `shape_key is None`, OR
             - `shape_key` has not yet been verified since the last capture/recapture of `trace_name`.
        3. L1 growth is ALWAYS a hard error (even when `prog_cache_grew=True`).
        4. Unlisted DRAM growth is a hard error unless `prog_cache_grew=True`, the arena
           placeholder is held (so no new DRAM buffer can land in the arena, which is checked), there are no
           more new buffers than new programs, and cumulative persistent program-cache DRAM stays
           within `_prog_cache_dram_bound_per_bank`. `prog_cache_grew` is the number of new programs.
        """
        entry = self.entries.get(trace_name)
        if entry is None:
            raise RuntimeError(f"HARD GUARD: no arena entry recorded for live trace '{trace_name}'")

        if extra_dram_ranges:
            self.assert_live_ranges_disjoint(trace_name, extra_dram_ranges, label="persistent_prog_dram")

        # 1. Disjointness on ALL chips + sum unique per-bank DRAM sizes (chip 0 canonical)
        seen_addrs_c0: Dict[int, int] = {}
        for tname, t in live_tensors_named:
            if t is None:
                continue
            per_chip = self._ranges_on_every_chip(trace_name, tname, t, len(entry.arena_ranges_per_chip))
            for chip_i, (t0, t_sz) in enumerate(per_chip):
                for s0, s_sz in entry.dram_scratch_ranges:
                    if ranges_overlap(t0, t_sz, s0, s_sz):
                        raise RuntimeError(
                            f"HARD GUARD ({trace_name}, chip={chip_i}): live-at-yield tensor '{tname}' "
                            f"DRAM [{t0:#x}, {t0 + t_sz:#x}) overlaps recorded trace scratch "
                            f"[{s0:#x}, {s0 + s_sz:#x})!"
                        )
            c0_addr, c0_sz = per_chip[0]
            if c0_addr not in seen_addrs_c0:
                seen_addrs_c0[c0_addr] = c0_sz

        verified = self._verified_shapes.setdefault(trace_name, set())
        need_mem_view = (
            force_mem_view
            or self.strict_accounting
            or prog_cache_grew
            or (shape_key is None)
            or (shape_key not in verified)
        )
        if not need_mem_view:
            return

        listed_dram_sum = sum(seen_addrs_c0.values())

        # 2. Mechanical DRAM & L1 accounting against CAPTURE-TIME baselines
        t0 = time.perf_counter_ns()
        cur_dram = get_dram_allocated_per_bank(self.md, ttnn_mod=self._ttnn)
        cur_l1 = get_l1_allocated_per_bank(self.md, ttnn_mod=self._ttnn)
        self._mem_view_ns += time.perf_counter_ns() - t0
        self._mem_view_calls += 1

        # Rule 2: L1 growth is ALWAYS a hard error (L1 scratch is NOT protected by DRAM placeholder!)
        if cur_l1 > entry.capture_l1_per_bank:
            raise RuntimeError(
                f"HARD GUARD ({trace_name}): L1 live-at-yield delta is non-zero "
                f"({cur_l1 - entry.capture_l1_per_bank} B/bank above capture baseline {entry.capture_l1_per_bank} B/bank)!"
            )

        actual_dram_delta = (cur_dram - self._arena_owned_dram_per_bank()) - entry.capture_dram_per_bank
        expected_dram_delta = listed_dram_sum + self._prog_cache_persistent_dram_per_bank
        unexplained = actual_dram_delta - expected_dram_delta
        if unexplained != 0:
            if prog_cache_grew and unexplained > 0:
                if entry.placeholder is None:
                    raise RuntimeError(
                        f"HARD GUARD ({trace_name}): persistent program-cache DRAM delta (+{unexplained} B/bank) "
                        f"with NO arena placeholder held!"
                    )
                wrong = self._check_new_programs(trace_name, entry, int(prog_cache_grew), len(seen_addrs_c0))
                new_total = self._prog_cache_persistent_dram_per_bank + unexplained
                self._prog_cache_persistent_dram_per_bank = new_total
                self._prog_cache_dram_events += 1
                if unexplained > self._prog_cache_max_single_delta_per_bank:
                    self._prog_cache_max_single_delta_per_bank = unexplained
                if new_total > self._prog_cache_dram_bound_per_bank:
                    wrong = (f"persistent program-cache DRAM exceeded bound! total={new_total * self.num_dram_banks / 1024**2:.3f} MiB/chip "
                             f"(delta=+{unexplained} B/bank) > bound={self._prog_cache_dram_bound_per_bank * self.num_dram_banks / 1024**2:.2f} MiB/chip")
                if wrong:
                    raise PrefillMemoryError(f"HARD GUARD ({trace_name}): {wrong}")
            else:
                raise RuntimeError(
                    f"HARD GUARD ({trace_name}): DRAM live-at-yield accounting mismatch! "
                    f"actual_delta={actual_dram_delta} B/bank (cur_excl_arena={cur_dram - self._arena_owned_dram_per_bank()}, "
                    f"capture_excl_arena={entry.capture_dram_per_bank}) "
                    f"!= expected={expected_dram_delta} B/bank "
                    f"(listed_live_sum={listed_dram_sum} + prog_cache_persistent={self._prog_cache_persistent_dram_per_bank}, "
                    f"{len(seen_addrs_c0)} unique listed tensors)"
                )
        if shape_key is not None:
            verified.add(shape_key)

    def assert_post_prefill_zero_leak(
        self,
        *,
        extra_live_tensors: Sequence[Tuple[str, Any]] = (),
        prog_cache_grew: int = 0,
        shape_key: Optional[Any] = None,
    ) -> None:
        """Mechanically verify 0 unlisted DRAM bytes (or bounded outside-arena prog-cache DRAM
        when `prog_cache_grew=True`) and 0 L1 bytes remain allocated vs capture baseline.

        When `shape_key` is provided, gates `GetMemoryView` identically to yield accounting:
        runs on first prefill per shape, on any `prog_cache_grew`, after any recapture, and
        always under `strict_accounting`. Cheap address disjointness always runs, against the
        scratch of every persistent trace, since any of them may be replayed next.
        """
        if not self.entries:
            return
        for name in self.entries:
            self.assert_live_disjoint(name, extra_live_tensors)
        first_name = next(iter(self.entries.keys()))
        self.assert_yield_accounting(
            first_name,
            extra_live_tensors,
            shape_key=shape_key,
            force_mem_view=(shape_key is None),
            prog_cache_grew=prog_cache_grew,
        )

    def assert_l1_zero_delta(self, baseline_l1_per_bank: int) -> None:
        """Mechanically verify zero L1 bytes are newly allocated & live above baseline."""
        cur_l1 = get_l1_allocated_per_bank(self.md, ttnn_mod=self._ttnn)
        if cur_l1 > baseline_l1_per_bank:
            raise RuntimeError(
                f"HARD GUARD: L1 live-at-yield delta is non-zero ({cur_l1 - baseline_l1_per_bank} B/bank "
                f"above baseline {baseline_l1_per_bank} B/bank)!"
            )

    def stats(self) -> Dict[str, Any]:
        avg_us = (self._mem_view_ns / self._mem_view_calls / 1000.0) if self._mem_view_calls > 0 else 0.0
        plug_bytes = sum(bpb for _, bpb in self._hole_plugs) * self.num_dram_banks
        seen_ph_ids = set()
        arena_bytes = 0
        if self._shared_placeholder is not None and self._shared_arena_per_chip:
            seen_ph_ids.add(id(self._shared_placeholder))
            arena_bytes += int(self._shared_arena_per_chip[0][1]) * self.num_dram_banks
        for e in self.entries.values():
            if e.placeholder is not None and id(e.placeholder) not in seen_ph_ids and e.arena_ranges_per_chip:
                seen_ph_ids.add(id(e.placeholder))
                arena_bytes += int(e.arena_ranges_per_chip[0][1]) * self.num_dram_banks
        return {
            "active_traces": sorted(self.entries.keys()),
            "arena_shape": list(self.arena_shape),
            "shared_arena_active": self._shared_placeholder is not None,
            "strict_accounting": self.strict_accounting,
            "scratch_range_counts": {k: len(v.dram_scratch_ranges) for k, v in self.entries.items()},
            "chips_checked": {k: len(v.arena_ranges_per_chip) for k, v in self.entries.items()},
            "scratch_span_bytes_per_chip": {
                k: (max(a + n for a, n in v.dram_scratch_ranges) - v.arena_ranges_per_chip[0][0]) * self.num_dram_banks
                for k, v in self.entries.items()
            },
            "hole_plug_count": len(self._hole_plugs),
            "hole_plug_bytes_per_chip": plug_bytes,
            "arena_placeholder_bytes_per_chip": arena_bytes,
            "total_arena_and_plug_bytes_per_chip": plug_bytes + arena_bytes,
            "capture_timings_ms": dict(self._capture_timings_ms),
            "mem_view_calls": self._mem_view_calls,
            "mem_view_avg_us": round(avg_us, 2),
            "prog_cache_persistent_dram_bytes_per_chip": self._prog_cache_persistent_dram_per_bank * self.num_dram_banks,
            "prog_cache_persistent_dram_mib_per_chip": round(
                (self._prog_cache_persistent_dram_per_bank * self.num_dram_banks) / (1024 ** 2), 4
            ),
            "prog_cache_dram_bound_mib_per_chip": round(
                (self._prog_cache_dram_bound_per_bank * self.num_dram_banks) / (1024 ** 2), 2
            ),
            "prog_cache_dram_events": self._prog_cache_dram_events,
            "prog_cache_max_single_delta_bytes_per_chip": self._prog_cache_max_single_delta_per_bank * self.num_dram_banks,
        }

    def release(self, trace_name: str) -> None:
        self._verified_shapes.pop(trace_name, None)
        entry = self.entries.pop(trace_name, None)
        if entry is not None and entry.placeholder is not None:
            if entry.placeholder is self._shared_placeholder:
                # Only deallocate shared placeholder when the last trace using it is released
                if not any(e.placeholder is self._shared_placeholder for e in self.entries.values()):
                    ph = self._shared_placeholder
                    self._shared_placeholder = None
                    self._shared_arena_per_chip = None
                    ph.deallocate(True)
            else:
                entry.placeholder.deallocate(True)

    def release_all(self) -> None:
        for name in list(self.entries.keys()):
            self.release(name)
