#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU fake-backend tests + mutations for B7 TraceScratchArena, complete DRAM/L1 yield accounting,
no-swallowed-exceptions 4-chip checks, dynamic --concurrent-decode-share policy, and fallback counter."""
from __future__ import annotations

import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple
from unittest.mock import MagicMock, patch

import torch

if "ttnn" not in sys.modules:
    def _any_attr(name: str) -> MagicMock:
        if name.startswith("__"):
            raise AttributeError(name)
        return MagicMock()

    sys.modules["ttnn"] = ModuleType("ttnn")
    sys.modules["ttnn"].__getattr__ = _any_attr
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn  # type: ignore[attr-defined]

from ttmx.api.server import InProcessEngine
from ttmx.backend.fake import FakeModelAdapter
from ttmx.backend.ttnn import trace_arena as ta
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.core.interfaces import SamplingConfig, StepCmd, StepResult
from ttmx.core.scheduler import compute_yield_policy
from ttmx.tests.arena_health import assert_arena_guard_active


class _FakeDeviceTensor:
    def __init__(self, addr: int, n_pages: int = 8, page_sz: int = 2048, *, fail_dealloc: bool = False) -> None:
        self._addr = int(addr)
        self._n_pages = int(n_pages)
        self._page_sz = int(page_sz)
        self._fail_dealloc = fail_dealloc
        self.deallocated = False

    def buffer_address(self) -> int:
        return self._addr

    def buffer_num_pages(self) -> int:
        return self._n_pages

    def buffer_aligned_page_size(self) -> int:
        return self._page_sz

    def deallocate(self, force: bool = True) -> None:
        if self._fail_dealloc:
            raise RuntimeError("simulated deallocate failure")
        self.deallocated = True


class _FakeMultiChipTensor:
    def __init__(self, chip_tensors: List[_FakeDeviceTensor], *, fail_dealloc: bool = False) -> None:
        self.chips = chip_tensors
        self._fail_dealloc = fail_dealloc
        self.deallocated = False

    def deallocate(self, force: bool = True) -> None:
        if self._fail_dealloc:
            raise RuntimeError("simulated placeholder deallocate failure")
        self.deallocated = True
        for c in self.chips:
            c.deallocate(force)


class _FakeTTNN:
    """4-chip fake ttnn module tracking DRAM & L1 bytes/bank for TraceScratchArena CPU testing."""

    bfloat16 = "bfloat16"
    TILE_LAYOUT = "TILE_LAYOUT"
    BufferType = SimpleNamespace(DRAM="DRAM", L1="L1")

    def __init__(
        self,
        *,
        arena_addrs: Sequence[int],
        graph_nodes: List[dict],
        dram_bytes_per_bank: int = 10_000_000,
        l1_bytes_per_bank: int = 4096,
        fail_get_device_tensors: bool = False,
        fail_placeholder_dealloc: bool = False,
    ) -> None:
        self._arena_addrs = list(arena_addrs)
        self._graph_nodes = list(graph_nodes)
        self.dram_bytes_per_bank = int(dram_bytes_per_bank)
        self.l1_bytes_per_bank = int(l1_bytes_per_bank)
        self.fail_get_device_tensors = fail_get_device_tensors
        self.fail_placeholder_dealloc = fail_placeholder_dealloc
        self._from_torch_calls = 0

        class _Graph:
            RunMode = SimpleNamespace(NORMAL="NORMAL")

            def __init__(self, outer: "_FakeTTNN") -> None:
                self._outer = outer

            def begin_graph_capture(self, mode: Any) -> None:
                pass

            def end_graph_capture(self) -> List[dict]:
                return list(self._outer._graph_nodes)

        class _Device:
            def __init__(self, outer: "_FakeTTNN") -> None:
                self._outer = outer

            def get_memory_view(self, md: Any, buf_type: Any) -> Any:
                if buf_type == _FakeTTNN.BufferType.DRAM:
                    return SimpleNamespace(total_bytes_allocated_per_bank=self._outer.dram_bytes_per_bank)
                return SimpleNamespace(total_bytes_allocated_per_bank=self._outer.l1_bytes_per_bank)

        self.graph = _Graph(self)
        self.device = _Device(self)
        self.buffers: List[Any] = []  # (address, bytes per bank), next to the arena's placeholder
        self._ttnn = SimpleNamespace(reports=SimpleNamespace(get_buffers=self._get_buffers))

    def _get_buffers(self, devices: Sequence[Any]) -> List[Any]:
        return [SimpleNamespace(address=a, max_size_per_bank=n, buffer_type=self.BufferType.DRAM)
                for a, n in [(self._arena_addrs[0], 16384 // 8 * 2048), *self.buffers]]

    def from_torch(self, tensor: torch.Tensor, **kwargs: Any) -> _FakeMultiChipTensor:
        self._from_torch_calls += 1
        # Arena size = 4 MiB/bank = 2048 pages/bank * 2048 B/page (8 banks -> 16384 total pages)
        # Only fail dealloc on the second call (the locked placeholder), not the probe alloc
        fail_d = self.fail_placeholder_dealloc and (self._from_torch_calls >= 2)
        return _FakeMultiChipTensor(
            [_FakeDeviceTensor(a, n_pages=16384, page_sz=2048) for a in self._arena_addrs],
            fail_dealloc=fail_d,
        )

    def get_device_tensors(self, t: Any) -> List[_FakeDeviceTensor]:
        if self.fail_get_device_tensors:
            raise RuntimeError("simulated get_device_tensors failure")
        if isinstance(t, _FakeMultiChipTensor):
            return list(t.chips)
        return [t]


DRAM, L1, TRACE = 0, 1, 4  # tt::tt_metal::BufferType


def _alloc_node(addr: int, bytes_per_bank: int, buffer_type: int = DRAM) -> dict:
    """A `buffer_allocate` node as ttnn.graph writes it: trace command buffers also have type "DRAM"."""
    return {"node_type": "buffer_allocate", "params": {
        "type": "L1" if buffer_type == L1 else "DRAM", "buffer_type": buffer_type, "address": addr,
        "size": bytes_per_bank * (1 if buffer_type == L1 else 8), "max_size_per_bank": bytes_per_bank,
    }}


def _make_clean_arena(
    *,
    fail_get_device_tensors: bool = False,
    fail_placeholder_dealloc: bool = False,
) -> Tuple[ta.TraceScratchArena, _FakeTTNN]:
    graph_nodes = [
        _alloc_node(0x200000, 4096),
        _alloc_node(0x210000, 8192),
        _alloc_node(0xFE000000, 65536, buffer_type=TRACE),
        _alloc_node(0x10000, 16384, buffer_type=L1),
    ]
    fake_ttnn = _FakeTTNN(
        arena_addrs=[0x200000, 0x200000, 0x200000, 0x200000],
        graph_nodes=graph_nodes,
        dram_bytes_per_bank=10_000_000,
        l1_bytes_per_bank=4096,
        fail_get_device_tensors=fail_get_device_tensors,
        fail_placeholder_dealloc=fail_placeholder_dealloc,
    )
    arena = ta.TraceScratchArena(mesh_device=object(), ttnn_mod=fake_ttnn)
    return arena, fake_ttnn


def test_arena_capture_and_complete_accounting() -> None:
    arena, fake_ttnn = _make_clean_arena()
    entry = arena.capture_with_arena("m3a_batched_B4_K2048", lambda: None)
    assert entry.capture_dram_per_bank == 10_000_000 - 4_194_304
    assert entry.capture_l1_per_bank == 4096
    assert len(entry.dram_scratch_ranges) == 2

    # Allocate 2 live tensors: each 8 pages / 8 banks * 2048 B = 2048 B/bank -> total +4096 B/bank
    live_ok = [
        ("streams[0]", _FakeMultiChipTensor([_FakeDeviceTensor(0x700000, 8, 2048) for _ in range(4)])),
        ("k3_bufs[2048].q_c", _FakeMultiChipTensor([_FakeDeviceTensor(0x800000, 8, 2048) for _ in range(4)])),
    ]
    fake_ttnn.dram_bytes_per_bank = 10_000_000 + 4096
    # First yield of shape (2048, 2048) runs get_memory_view; second yield skips get_memory_view
    arena.assert_yield_accounting("m3a_batched_B4_K2048", live_ok, shape_key=(2048, 2048))
    assert arena.stats()["mem_view_calls"] == 1
    arena.assert_yield_accounting("m3a_batched_B4_K2048", live_ok, shape_key=(2048, 2048))
    assert arena.stats()["mem_view_calls"] == 1
    # New chunk shape runs get_memory_view again
    arena.assert_yield_accounting("m3a_batched_B4_K2048", live_ok, shape_key=(512, 512))
    assert arena.stats()["mem_view_calls"] == 2
    # Recapture clears verified shapes -> redoes get_memory_view for (2048, 2048)!
    fake_ttnn.dram_bytes_per_bank = 10_000_000
    arena.release("m3a_batched_B4_K2048")
    arena.capture_with_arena("m3a_batched_B4_K2048", lambda: None)
    fake_ttnn.dram_bytes_per_bank = 10_000_000 + 4096
    arena.assert_yield_accounting("m3a_batched_B4_K2048", live_ok, shape_key=(2048, 2048))
    assert arena.stats()["mem_view_calls"] == 3
    # Strict mode runs get_memory_view on EVERY yield
    arena.strict_accounting = True
    arena.assert_yield_accounting("m3a_batched_B4_K2048", live_ok, shape_key=(2048, 2048))
    assert arena.stats()["mem_view_calls"] == 4
    arena.strict_accounting = False

    arena.release_all()
    assert entry.placeholder.deallocated
    assert not arena.entries


def test_unlisted_live_tensor_raises_accounting_mismatch() -> None:
    """Item 1: An unlisted live tensor allocated after capture MUST raise HARD GUARD."""
    arena, fake_ttnn = _make_clean_arena()
    arena.capture_with_arena("m3a_batched_B4_K2048", lambda: None)
    # 1 listed tensor (2048 B/bank) + 1 UNLISTED tensor (4096 B/bank) = +6144 B/bank total
    live_partial = [
        ("streams[0]", _FakeMultiChipTensor([_FakeDeviceTensor(0x700000, 8, 2048) for _ in range(4)])),
    ]
    fake_ttnn.dram_bytes_per_bank = 10_000_000 + 6144
    try:
        arena.assert_yield_accounting("m3a_batched_B4_K2048", live_partial)
        raise AssertionError("Expected HARD GUARD on unlisted live tensor!")
    except RuntimeError as exc:
        assert "DRAM live-at-yield accounting mismatch" in str(exc), str(exc)


def test_l1_alloc_between_capture_and_prefill_raises() -> None:
    """Item 1: L1 baseline is from capture time, so an L1 buffer made before prefill start raises."""
    arena, fake_ttnn = _make_clean_arena()
    arena.capture_with_arena("m3a_batched_B4_K2048", lambda: None)
    # L1 grows by 8192 B/bank between capture and prefill start
    fake_ttnn.l1_bytes_per_bank = 4096 + 8192
    try:
        arena.assert_yield_accounting("m3a_batched_B4_K2048", [])
        raise AssertionError("Expected HARD GUARD on capture-time L1 delta!")
    except RuntimeError as exc:
        assert "L1 live-at-yield delta is non-zero" in str(exc), str(exc)


def test_scratch_outside_arena_fails_capture() -> None:
    graph_nodes = [_alloc_node(0x100000, 4096)]
    fake_ttnn = _FakeTTNN(arena_addrs=[0x200000, 0x200000, 0x200000, 0x200000], graph_nodes=graph_nodes)
    arena = ta.TraceScratchArena(mesh_device=object(), ttnn_mod=fake_ttnn)
    released = [False]
    try:
        arena.capture_with_arena(
            "m3a_batched_B4_K2048",
            lambda: None,
            release_on_fail=lambda: released.__setitem__(0, True),
        )
        raise AssertionError("Expected CAPTURE FAIL when scratch landed outside arena")
    except RuntimeError as exc:
        assert "CAPTURE FAIL" in str(exc) and "outside arena" in str(exc), str(exc)
        assert released[0] is True


# Live server: 192 MiB trace region, KV pool filling the rest. The arena starts at 0xF11B4180 (seen with the real
# allocator); tensors can reach up to the trace region at 0xFD800000.
LIVE_ARENA = 0xF11B4180
TRACE_REGION = 0xFD800000


def _make_live_arena(nodes: List[dict]) -> Tuple[ta.TraceScratchArena, _FakeTTNN]:
    fake_ttnn = _FakeTTNN(arena_addrs=[LIVE_ARENA] * 4, graph_nodes=nodes, dram_bytes_per_bank=10_000_000)
    return ta.TraceScratchArena(mesh_device=object(), ttnn_mod=fake_ttnn), fake_ttnn


def _capture(arena: ta.TraceScratchArena, shared: bool, release=None) -> None:
    if shared:
        arena.capture_batch_into_shared_arena([("m3a_batched_B4_K2048", lambda: None, release)])
    else:
        arena.capture_with_arena("m3a_batched_B4_K2048", lambda: None, release_on_fail=release)


def test_live_layout_records_scratch_near_the_trace_region() -> None:
    for shared in (False, True):
        arena, fake_ttnn = _make_live_arena([
            _alloc_node(LIVE_ARENA, 4096), _alloc_node(LIVE_ARENA + 0x10000, 8192),
            _alloc_node(TRACE_REGION + 0x100000, 65536, buffer_type=TRACE),
        ])
        _capture(arena, shared)
        entry = arena.entries["m3a_batched_B4_K2048"]
        assert entry.dram_scratch_ranges == [(LIVE_ARENA, 4096), (LIVE_ARENA + 0x10000, 8192)]
        st = arena.stats()
        assert st["scratch_span_bytes_per_chip"]["m3a_batched_B4_K2048"] == (0x10000 + 8192) * 8
        assert assert_arena_guard_active({"trace_arena": st}) is st
        overlapping = _FakeMultiChipTensor([_FakeDeviceTensor(LIVE_ARENA + 0x10000, 8, 2048) for _ in range(4)])
        fake_ttnn.dram_bytes_per_bank += 2048
        _expect("overlaps recorded trace scratch", lambda: arena.assert_yield_accounting(
            "m3a_batched_B4_K2048", [("streams[0]", overlapping)]))

        # scratch past the end of the arena, still below the trace region
        arena, _ = _make_live_arena([_alloc_node(LIVE_ARENA, 4096), _alloc_node(LIVE_ARENA + 4_194_304, 4096)])
        released: List[int] = []
        _expect("outside arena", lambda: _capture(arena, shared, lambda: released.append(1)))
        assert released and not arena.entries


def test_nothing_recorded_or_checked_raises() -> None:
    for shared in (False, True):
        arena, _ = _make_live_arena([_alloc_node(TRACE_REGION, 65536, buffer_type=TRACE), _alloc_node(0x10000, 64, L1)])
        released: List[int] = []
        _expect("no DRAM scratch was recorded", lambda: _capture(arena, shared, lambda: released.append(1)))
        assert released and not arena.entries
        arena, fake_ttnn = _make_live_arena([_alloc_node(LIVE_ARENA, 4096)])
        fake_ttnn.get_device_tensors = lambda t: []
        _expect("empty list", lambda: _capture(arena, shared))
    # a live tensor that is only looked up on one chip
    arena, fake_ttnn = _make_clean_arena()
    _capture(arena, True)
    fake_ttnn.dram_bytes_per_bank += 2048
    one_chip = _FakeMultiChipTensor([_FakeDeviceTensor(0x700000, 8, 2048)])
    _expect("found on 1 chips", lambda: arena.assert_yield_accounting("m3a_batched_B4_K2048", [("x", one_chip)]))
    # and what the gates check in /health
    good = arena.stats()
    for bad in (
        None, {}, {**good, "active_traces": []}, {**good, "scratch_range_counts": {"m3a_batched_B4_K2048": 0}},
        {**good, "chips_checked": {"m3a_batched_B4_K2048": 0}},
    ):
        _expect("guard is inactive", lambda: assert_arena_guard_active({"trace_arena": bad}))


def test_arena_holds_the_long_tier() -> None:
    """The tier above 2,048 tokens scores the whole KV pool: 148.65 MiB of scratch for 6,334 blocks, not 32 MiB."""
    from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner

    def arena_bytes(blocks: int, tiers: Tuple[int, ...]) -> int:
        runner = object.__new__(NemoChonkBatchedRunner)
        runner.use_lc1_sparse, runner.kv_tiers, runner.batch_buckets = True, tiers, (2, 4, 8)
        runner.dsa_ids, runner._total_pool_blocks = [5], blocks
        runner.model = SimpleNamespace(mixers={5: SimpleNamespace(idx_head_dim=128)})
        _, _, rows, cols = runner._trace_arena_shape()
        return rows * cols * 2

    assert arena_bytes(6334, (2048,)) == 32 * 2**20
    # measured with the real allocator and the real graphs: peak of all (B, tier) traces for this pool
    assert 148.65 * 2**20 + 4 * 2**20 <= arena_bytes(6334, (2048, 262144)) <= 170 * 2**20
    assert arena_bytes(513, (2048, 4096)) == 32 * 2**20


SOLO_TRACES = ("decode_m1_short", "verify_m4_short", "rollback_0")


def _capture_like_the_server(scratch: Dict[str, List[dict]]):
    """The real `capture_persistent_traces` with one batched trace and three solo traces on a fake ttnn."""
    from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner

    arena, fake_ttnn = _make_live_arena([])
    sess = DeviceSession(fabric_config="stub")
    sess.mesh_device = SimpleNamespace(num_program_cache_entries=lambda: 100)
    sess.release_trace = lambda name: sess._captured_traces.pop(name, None)
    runner = object.__new__(NemoChonkBatchedRunner)
    vars(runner).update(
        session=sess, md=None, rep=None, batch_buckets=(2,), kv_tiers=(2048,), _trace_names={}, _trace_arena=arena,
    )
    batched = [_alloc_node(LIVE_ARENA, 4096)]
    runner._run_batched_graph = lambda B, K: setattr(fake_ttnn, "_graph_nodes", batched)
    solo = [(n, lambda n=n: setattr(fake_ttnn, "_graph_nodes", scratch[n])) for n in SOLO_TRACES]
    region = SimpleNamespace(total_bytes_allocated_per_bank=0, total_bytes_per_bank=0, num_banks=8)
    with patch("ttmx.models.nemochonk.batched_runner.ttnn.device", SimpleNamespace(get_memory_view=lambda *a: region),
               create=True):
        kept = runner.capture_persistent_traces(solo)
    return arena, fake_ttnn, sess, kept


def _solo_scratch(**changed: List[dict]) -> Dict[str, List[dict]]:
    return {**{n: [_alloc_node(LIVE_ARENA + 0x10000 * (i + 1), 8192)] for i, n in enumerate(SOLO_TRACES)}, **changed}


def test_solo_traces_are_guarded_like_batched_ones() -> None:
    arena, fake_ttnn, sess, kept = _capture_like_the_server(_solo_scratch())
    assert kept and set(sess._captured_traces) == {"m3a_batched_B2_K2048", *SOLO_TRACES}
    assert set(arena.arena_protected_trace_names()) == set(sess._captured_traces)
    st = assert_arena_guard_active({"trace_arena": arena.stats()})
    assert st["scratch_range_counts"]["rollback_0"] == 1 and st["arena_placeholder_bytes_per_chip"] == 32 * 2**20
    # after a prefill: a tensor that overlaps only the last solo trace's scratch, and only on chip 3
    addrs = [0xE0000000] * 3 + [LIVE_ARENA + 0x30000 + 0x800]
    listed = [("conv_tail3", _FakeMultiChipTensor([_FakeDeviceTensor(a, 8, 2048) for a in addrs]))]
    fake_ttnn.dram_bytes_per_bank += 2048
    _expect("(rollback_0, chip=3)", lambda: arena.assert_post_prefill_zero_leak(extra_live_tensors=listed))
    _expect("DRAM live-at-yield accounting mismatch", arena.assert_post_prefill_zero_leak)
    fake_ttnn.dram_bytes_per_bank -= 2048
    arena.assert_post_prefill_zero_leak()
    fake_ttnn.l1_bytes_per_bank += 64
    _expect("L1 live-at-yield delta", arena.assert_post_prefill_zero_leak)
    # a solo trace whose scratch is not recorded, or lies outside the arena, fails the start
    _expect("CAPTURE FAIL (verify_m4_short): no DRAM scratch",
            lambda: _capture_like_the_server(_solo_scratch(verify_m4_short=[])))
    _expect("CAPTURE FAIL (decode_m1_short): chip=0", lambda: _capture_like_the_server(
        _solo_scratch(decode_m1_short=[_alloc_node(LIVE_ARENA + 4_194_304 - 64, 128)])))


def test_graphs_are_compiled_for_the_l1_memory_of_the_capture() -> None:
    """tt-metal picks a matmul program by the free L1 memory; buffers allocated after a warmup must not break a capture."""
    device = SimpleNamespace(l1=0, programs=set())
    device.num_program_cache_entries = lambda: len(device.programs)
    sess = DeviceSession(fabric_config="stub")
    sess.mesh_device = device

    def graph() -> None:
        program = ("matmul", 8 if device.l1 < 100 else 4)
        if sess._capturing_trace_id is not None:
            assert program in device.programs, "Cannot load new binaries during trace capture"
        device.programs.add(program)

    def capture() -> None:
        with sess.capture_trace("m3a_batched_B2_K262144"):
            graph()

    graph()  # when the batched runner is built
    device.l1 = 200  # the solo runner's buffers
    _expect("Cannot load new binaries", capture)
    runs = []
    sess.compile_for_capture(lambda: (runs.append(1), graph()))
    assert len(runs) == 2, "a run that compiled something is repeated"
    capture()
    _expect("are active", lambda: sess.compile_for_capture(graph))
    sess._captured_traces.clear()
    _expect("compile new programs on every run", lambda: sess.compile_for_capture(lambda: device.programs.add(len(device.programs))))


def _expect(text: str, fn) -> None:
    try:
        fn()
    except (RuntimeError, AssertionError) as exc:
        assert text in str(exc), str(exc)
        return
    raise AssertionError(f"expected an error with {text!r}")


def test_4chip_overlap_only_on_chip3_raises() -> None:
    """Item 2 + 5: 4 chips, overlap ONLY on chip 3 must raise HARD GUARD."""
    arena, fake_ttnn = _make_clean_arena()
    arena.capture_with_arena("m3a_batched_B4_K2048", lambda: None)
    bad_chip3 = _FakeMultiChipTensor([
        _FakeDeviceTensor(0x700000, 8, 2048),  # chip 0 clean
        _FakeDeviceTensor(0x700000, 8, 2048),  # chip 1 clean
        _FakeDeviceTensor(0x700000, 8, 2048),  # chip 2 clean
        _FakeDeviceTensor(0x210800, 8, 2048),  # chip 3 overlaps [0x210000, 0x212000)!
    ])
    fake_ttnn.dram_bytes_per_bank = 10_000_000 + 2048
    try:
        arena.assert_yield_accounting("m3a_batched_B4_K2048", [("streams[2]", bad_chip3)])
        raise AssertionError("Expected HARD GUARD on chip 3 overlap")
    except RuntimeError as exc:
        assert "HARD GUARD" in str(exc) and "chip=3" in str(exc) and "streams[2]" in str(exc), str(exc)


def test_no_swallowed_exceptions_in_trace_arena() -> None:
    """Item 2: get_device_tensors failure and release() deallocate failure MUST raise."""
    arena_gdt, fake_gdt = _make_clean_arena(fail_get_device_tensors=False)
    arena_gdt.capture_with_arena("t0", lambda: None)
    fake_gdt.fail_get_device_tensors = True
    t = _FakeMultiChipTensor([_FakeDeviceTensor(0x700000, 8, 2048) for _ in range(4)])
    try:
        arena_gdt.assert_yield_accounting("t0", [("x", t)])
        raise AssertionError("Expected get_device_tensors failure to propagate!")
    except RuntimeError as exc:
        assert "simulated get_device_tensors failure" in str(exc), str(exc)

    arena_rel, _ = _make_clean_arena(fail_placeholder_dealloc=True)
    arena_rel.capture_with_arena("t1", lambda: None)
    try:
        arena_rel.release("t1")
        raise AssertionError("Expected release() deallocate failure to propagate!")
    except RuntimeError as exc:
        assert "simulated placeholder deallocate failure" in str(exc), str(exc)


def test_dynamic_yield_policy_adapts_to_measured_step_ms() -> None:
    """Item 4: budget = step * (1 - share) / share adapts across B=2/4/8 measured step durations."""
    b_fast, s_fast = compute_yield_policy(0.50, measured_step_ms=15.0)   # B=2 (~15 ms) -> budget < 26 ms -> 2 steps
    b_mid, s_mid = compute_yield_policy(0.50, measured_step_ms=30.0)     # B=4 (~30 ms) -> budget = 30 ms, 1 step
    b_slow, s_slow = compute_yield_policy(0.50, measured_step_ms=55.0)   # B=8 (~55 ms) -> budget = 55 ms, 1 step
    assert b_slow > b_mid >= b_fast
    assert s_mid == 1 and s_slow == 1 and s_fast >= 2
    assert abs(b_slow - 0.055) < 1e-4
    assert compute_yield_policy(0.01, 30.0) == compute_yield_policy(0.10, 30.0)
    assert compute_yield_policy(0.99, 30.0) == compute_yield_policy(0.85, 30.0)
    # Measured 85 ms prefill block with 23 ms B=4 traced step: 0.35 -> 2, 0.50 -> 4, 0.65 -> 7 steps
    _, st35 = compute_yield_policy(0.35, measured_step_ms=23.0, block_ms=85.0)
    _, st50 = compute_yield_policy(0.50, measured_step_ms=23.0, block_ms=85.0)
    _, st65 = compute_yield_policy(0.65, measured_step_ms=23.0, block_ms=85.0)
    assert st35 == 2 and st50 in (3, 4) and st65 >= 6, (st35, st50, st65)


class _TracedYieldFakeAdapter(FakeModelAdapter):
    def __init__(self, *, fallback_on_yield: bool = False, step_delay_s: float = 0.0) -> None:
        super().__init__(max_ctx=4096, kv_block_size=64, max_draft_k=0)
        self.supports_traced_yield = True
        self.last_step_traced = True
        self.fallback_on_yield = fallback_on_yield
        self.step_delay_s = float(step_delay_s)
        self.seen_modes: List[str] = []
        self.yield_cb_seen: List[bool] = []

    def prefill_chunk(
        self,
        slot: int,
        token_ids: Sequence[int],
        start_pos: int,
        block_table: Sequence[int],
        sampling: SamplingConfig,
        *,
        is_final: bool = True,
        use_solo_spec: bool = False,
        block_yield_cb=None,
        block_yield_budget_s: float = 0.045,
        full_prompt_ids=None,
        **prefix_args: Any,
    ) -> Tuple[int, Dict[str, Any]]:
        self.yield_cb_seen.append(block_yield_cb is not None)
        if block_yield_cb is not None:
            # Always passes live list (Item 3: single callback signature)
            block_yield_cb([])
            block_yield_cb([])
        return super().prefill_chunk(
            slot, token_ids, start_pos, block_table, sampling,
            is_final=is_final,
            use_solo_spec=use_solo_spec, block_yield_cb=None,
            block_yield_budget_s=block_yield_budget_s,
            full_prompt_ids=full_prompt_ids, **prefix_args,
        )

    def decode_step(self, cmd: StepCmd) -> StepResult:
        self.seen_modes.append(cmd.mode)
        if cmd.mode == "plain_yield_traced" and self.fallback_on_yield:
            self.last_step_traced = False
        else:
            self.last_step_traced = (cmd.mode != "plain_untraced")
        if self.step_delay_s > 0.0:
            time.sleep(self.step_delay_s)
        return super().decode_step(cmd)


def test_server_traced_yield_achieved_share_and_fallback() -> None:
    ad_lone = _TracedYieldFakeAdapter(fallback_on_yield=False)
    eng_lone = InProcessEngine(ad_lone, total_slots=4, concurrent_decode_share=0.50)
    try:
        out = list(eng_lone.generate([10] * 128, 4, temperature=0.0, spec_k=0))
        assert any(k == "done" for k, _ in out)
        assert ad_lone.yield_cb_seen == [False]
        assert eng_lone.mid_prefill_untraced_fallbacks == 0
    finally:
        eng_lone.close()

    for do_fb in (False, True):
        ad = _TracedYieldFakeAdapter(fallback_on_yield=do_fb, step_delay_s=0.002)
        eng = InProcessEngine(ad, total_slots=4, concurrent_decode_share=0.65)
        try:
            results: Dict[str, List[int]] = {}
            dec1_decoding = threading.Event()

            def _run(name: str, prompt: List[int], max_new: int) -> None:
                toks = []
                for k, v in eng.generate(prompt, max_new, temperature=0.0, spec_k=0):
                    if k == "tok":
                        toks.append(v)
                        if name == "dec1" and len(toks) == 2:
                            dec1_decoding.set()
                results[name] = toks

            t1 = threading.Thread(target=_run, args=("dec1", [1, 2, 3, 4], 300))
            t1.start()
            assert dec1_decoding.wait(timeout=60.0)
            t2 = threading.Thread(target=_run, args=("pf_long", [7] * 512, 8))
            t2.start()
            t1.join(timeout=60.0)
            t2.join(timeout=60.0)
            assert len(results.get("dec1", [])) == 300
            assert len(results.get("pf_long", [])) == 8
            assert "plain_yield_traced" in ad.seen_modes
            assert eng.concurrent_decode_time_s > 0.0
            if do_fb:
                assert eng.mid_prefill_untraced_fallbacks > 0
            else:
                assert eng.mid_prefill_untraced_fallbacks == 0
        finally:
            eng.close()


def test_mutations_catch_guard_removals() -> None:
    """Reviewer-required mutations: Item 1 (unlisted live tensor) + Item 2 (chip 3 only) + L1 + containment."""
    # Mutation 1 (Item 1): disable DRAM accounting -> test_unlisted_live_tensor_raises_accounting_mismatch MUST FAIL
    orig_dram = ta.get_dram_allocated_per_bank
    try:
        # Return capture baseline + listed sum? Even simpler: make get_dram return capture_dram + 2048 so mismatch vanishes
        ta.get_dram_allocated_per_bank = lambda md, ttnn_mod=None: 10_000_000 + 2048  # type: ignore[assignment]
        # Wait: capture_dram would also read 10_000_000 + 2048 -> delta=0 != 2048; instead mutate after capture:
        calls = [0]
        def _fake_dram(md, ttnn_mod=None):
            calls[0] += 1
            return 10_000_000 if calls[0] == 1 else (10_000_000 + 2048)
        ta.get_dram_allocated_per_bank = _fake_dram  # type: ignore[assignment]
        caught = False
        try:
            test_unlisted_live_tensor_raises_accounting_mismatch()
        except AssertionError:
            caught = True
        assert caught, "Mutation 1 (Item 1 unlisted tensor) NOT caught!"
    finally:
        ta.get_dram_allocated_per_bank = orig_dram

    # Mutation 2 (Item 2): silently check only chip 0 -> test_4chip_overlap_only_on_chip3_raises MUST FAIL
    orig_per_chip = ta.tensor_dram_ranges_per_chip
    try:
        ta.tensor_dram_ranges_per_chip = lambda t, **kw: orig_per_chip(t, **kw)[:1]  # type: ignore[assignment]
        caught = False
        try:
            test_4chip_overlap_only_on_chip3_raises()
        except AssertionError:
            caught = True
        assert caught, "Mutation 2 (Item 2 chip-3-only overlap) NOT caught!"
    finally:
        ta.tensor_dram_ranges_per_chip = orig_per_chip

    # Mutation 3: disable L1 check -> test_l1_alloc_between_capture_and_prefill_raises MUST FAIL
    orig_l1 = ta.get_l1_allocated_per_bank
    try:
        ta.get_l1_allocated_per_bank = lambda *a, **kw: 4096  # type: ignore[assignment]
        caught = False
        try:
            test_l1_alloc_between_capture_and_prefill_raises()
        except AssertionError:
            caught = True
        assert caught, "Mutation 3 (L1 capture baseline) NOT caught!"
    finally:
        ta.get_l1_allocated_per_bank = orig_l1

    # Mutation 4: disable arena containment -> test_scratch_outside_arena_fails_capture MUST FAIL
    orig_extract = ta.extract_graph_allocs
    try:
        ta.extract_graph_allocs = lambda *a, **kw: ([], [])  # type: ignore[assignment]
        caught = False
        try:
            test_scratch_outside_arena_fails_capture()
        except AssertionError:
            caught = True
        assert caught, "Mutation 4 (arena containment) NOT caught!"
    finally:
        ta.extract_graph_allocs = orig_extract

    # Mutation 5: the address limit that hid all scratch of the live server
    def _old_limit(nodes):
        dram, l1 = orig_extract(nodes)
        return [r for r in dram if r[0] < 0xF0000000], l1

    # Mutation 6: accept a trace without recorded scratch
    orig_check = ta.TraceScratchArena._check_scratch

    # Mutation 7: check the live tensors against the first trace only
    orig_disjoint = ta.TraceScratchArena.assert_live_disjoint

    def _first_only(self, name, live):
        if name == next(iter(self.entries)):
            orig_disjoint(self, name, live)

    def _accept_empty(name, ranges, arena_per_chip, release):
        if ranges:
            orig_check(name, ranges, arena_per_chip, release)

    for obj, name, mutant, test in (
        (ta, "extract_graph_allocs", _old_limit, test_live_layout_records_scratch_near_the_trace_region),
        (ta.TraceScratchArena, "_check_scratch", staticmethod(_accept_empty), test_nothing_recorded_or_checked_raises),
        (ta.TraceScratchArena, "assert_live_disjoint", _first_only, test_solo_traces_are_guarded_like_batched_ones),
        # Mutations 1-6 again, for the persistent solo traces
        (ta, "get_dram_allocated_per_bank", lambda *a, **kw: 0, test_solo_traces_are_guarded_like_batched_ones),
        (ta, "tensor_dram_ranges_per_chip", lambda t, **kw: orig_per_chip(t, **kw)[:1],
         test_solo_traces_are_guarded_like_batched_ones),
        (ta, "get_l1_allocated_per_bank", lambda *a, **kw: 0, test_solo_traces_are_guarded_like_batched_ones),
        (ta, "extract_graph_allocs", _old_limit, test_solo_traces_are_guarded_like_batched_ones),
        (ta.TraceScratchArena, "_check_scratch", staticmethod(_accept_empty), test_solo_traces_are_guarded_like_batched_ones),
        (ta.TraceScratchArena, "_check_scratch", staticmethod(lambda *a: None), test_solo_traces_are_guarded_like_batched_ones),
    ):
        with patch.object(obj, name, mutant):
            try:
                test()
            except (AssertionError, RuntimeError):
                continue
        raise AssertionError(f"mutation of {name} NOT caught!")

    print("  [mutations] 7/7 guard-removal mutations CAUGHT, 7 on the solo traces (unlisted-tensor, chip3-only, L1-capture, "
          "containment, address-limit, empty-ranges, first-trace-only)", flush=True)


def test_shared_single_arena_6_persistent_traces() -> None:
    """All 6 batched traces share ONE 32 MiB placeholder, 0 plug growth, exact accounting."""
    arena, fake_ttnn = _make_clean_arena()
    names = [f"m3a_batched_B{B}_K{K}" for B in (2, 4, 8) for K in (2048, 262144)]
    items = [(n, lambda: None, None) for n in names]
    entries = arena.capture_batch_into_shared_arena(items)
    assert len(entries) == 6
    st = arena.stats()
    assert st["shared_arena_active"] is True
    assert len(st["active_traces"]) == 6
    # Single shared 32 MiB placeholder (4 MiB/bank * 8 banks), NOT 6x!
    assert st["arena_placeholder_bytes_per_chip"] == 4_194_304 * 8

    # Accounting works identically for ANY of the 6 traces
    live_ok = [("streams[0]", _FakeMultiChipTensor([_FakeDeviceTensor(0x700000, 8, 2048) for _ in range(4)]))]
    fake_ttnn.dram_bytes_per_bank = 10_000_000 + 2048
    for n in names:
        arena.assert_yield_accounting(n, live_ok, shape_key=(2048, 2048))
    # Releasing 5 of 6 keeps shared placeholder alive; releasing 6th deallocates it
    shared_ph = arena._shared_placeholder
    for n in names[:-1]:
        arena.release(n)
        assert not shared_ph.deallocated
    arena.release(names[-1])
    assert shared_ph.deallocated
    assert arena._shared_placeholder is None


def test_option1_arena_only_prog_refresh_and_mutations() -> None:
    """Option 1 Rules 1-4:
    1. Solo trace live + growth -> HARD ERROR on baseline refresh; arena-only -> allowed.
    2. Program growth forces full DRAM+L1 accounting even on already-verified shape_key;
       L1 growth -> HARD ERROR; bounded outside-arena DRAM -> counted in stats();
       exceeding bound -> HARD ERROR.
    3. Persistent DRAM buffer inside the arena range -> HARD ERROR.
    """

    # --- Test 1: Solo trace live blocks baseline refresh ---
    class _FakeMD:
        def __init__(self) -> None:
            self.entries = 100
        def num_program_cache_entries(self) -> int:
            return self.entries

    sess = DeviceSession(fabric_config="stub")
    md = _FakeMD()
    sess.mesh_device = md
    sess._captured_traces = {"m3a_batched_B2_K2048": 1, "decode_m1_b32768": 2}
    sess._trace_prog_cache_baseline = 100
    md.entries = 104  # +4 programs compiled
    raised_solo = False
    try:
        sess.acknowledge_verified_prefill_programs(arena_protected_traces=["m3a_batched_B2_K2048"])
    except RuntimeError as e:
        raised_solo = "non-arena trace" in str(e) and "decode_m1_b32768" in str(e)
    assert raised_solo, "Option 1 Rule 1 violated: solo trace live did NOT block baseline refresh!"

    # Remove solo trace -> only arena-protected trace live -> refresh succeeds!
    sess._captured_traces = {"m3a_batched_B2_K2048": 1}
    delta = sess.acknowledge_verified_prefill_programs(arena_protected_traces=["m3a_batched_B2_K2048"])
    assert delta == 4
    assert sess._trace_prog_cache_baseline == 104
    assert sess.prog_cache_grew() == 0

    # --- Test 2: Program growth forces mem_view, counts outside-arena DRAM, raises on L1 or bound ---
    arena, fake_ttnn = _make_clean_arena()
    arena.capture_batch_into_shared_arena([("m3a_batched_B2_K2048", lambda: None, None)])
    live_ok = [("streams[0]", _FakeMultiChipTensor([_FakeDeviceTensor(0x700000, 8, 2048) for _ in range(4)]))]
    fake_ttnn.dram_bytes_per_bank = 10_000_000 + 2048
    # First yield verifies shape_key=(4096, 4096)
    arena.assert_yield_accounting("m3a_batched_B2_K2048", live_ok, shape_key=(4096, 4096))
    calls_before = arena.stats()["mem_view_calls"]

    # Second yield on SAME verified shape_key WITH prog_cache_grew=True and +12,288 B/bank persistent table DRAM
    fake_ttnn.dram_bytes_per_bank = 10_000_000 + 2048 + 12288
    LIVE, PROGRAM = (0x700000, 2048), (0x900000, 12288)
    fake_ttnn.buffers = [LIVE, (0x210000 + 4096, 12288)]
    try:
        arena.assert_yield_accounting("m3a_batched_B2_K2048", live_ok, shape_key=(4096, 4096), prog_cache_grew=1)
        raise AssertionError("a program in the scratch of the traces was not noticed")
    except RuntimeError as e:
        assert "in the scratch of the traces" in str(e), e
    leaky, leaky_ttnn = _make_clean_arena()
    leaky.capture_batch_into_shared_arena([("m3a_batched_B2_K2048", lambda: None, None)])
    leaky_ttnn.dram_bytes_per_bank, leaky_ttnn.buffers = 10_000_000 + 2048 + 12288, [LIVE, (0x900000, 8192), (0xA00000, 4096)]
    try:  # a tensor that nobody freed, next to a new program
        leaky.assert_yield_accounting("m3a_batched_B2_K2048", live_ok, prog_cache_grew=1)
        raise AssertionError("a leak next to a new program was not noticed")
    except ta.PrefillMemoryError as e:
        assert "2 unlisted DRAM buffers" in str(e), e
    leaky.assert_yield_accounting("m3a_batched_B2_K2048", live_ok)  # the next request does not pay for it
    calls_before = arena.stats()["mem_view_calls"]
    fake_ttnn.buffers = [LIVE, PROGRAM]
    arena.assert_yield_accounting("m3a_batched_B2_K2048", live_ok, shape_key=(4096, 4096), prog_cache_grew=1)
    st = arena.stats()
    assert st["mem_view_calls"] == calls_before + 1, "prog_cache_grew=True did NOT force get_memory_view!"
    assert st["prog_cache_persistent_dram_bytes_per_chip"] == 12288 * 8
    assert st["prog_cache_dram_events"] == 1

    # Third yield on SAME shape_key WITH prog_cache_grew=False and another +4096 B/bank leak -> MUST RAISE!
    fake_ttnn.dram_bytes_per_bank = 10_000_000 + 2048 + 12288 + 4096
    raised_leak = False
    try:
        arena.assert_yield_accounting("m3a_batched_B2_K2048", live_ok, shape_key=(4096, 4096), force_mem_view=True, prog_cache_grew=False)
    except RuntimeError as e:
        raised_leak = "DRAM live-at-yield accounting mismatch" in str(e)
    assert raised_leak, "Unlisted DRAM leak without prog_cache_grew did NOT raise!"

    # L1 growth during prog_cache_grew=True -> MUST RAISE (Rule 2 + Rule 4 mutation)!
    fake_ttnn.dram_bytes_per_bank = 10_000_000 + 2048 + 12288
    fake_ttnn.l1_bytes_per_bank = 4096 + 512
    raised_l1 = False
    try:
        arena.assert_yield_accounting("m3a_batched_B2_K2048", live_ok, shape_key=(4096, 4096), prog_cache_grew=True)
    except RuntimeError as e:
        raised_l1 = "L1 live-at-yield delta is non-zero" in str(e)
    assert raised_l1, "Option 1 Rule 2/4 violated: L1 growth under prog_cache_grew=True did NOT raise!"
    fake_ttnn.l1_bytes_per_bank = 4096

    # --- Test 3: Persistent buffer inside the arena range -> MUST RAISE (Rule 4 mutation) ---
    # Recorded scratch inside arena is [0x200000, 0x200000 + 4096) and [0x210000, 0x210000 + 8192)
    raised_inside = False
    try:
        arena.assert_yield_accounting(
            "m3a_batched_B2_K2048",
            live_ok,
            shape_key=(4096, 4096),
            prog_cache_grew=True,
            extra_dram_ranges=[(0x200200, 1024)],
        )
    except RuntimeError as e:
        raised_inside = "overlaps recorded trace scratch" in str(e)
    assert raised_inside, "Option 1 Rule 4 violated: persistent buffer inside arena range did NOT raise!"

    # --- Test 4: Exceeding persistent DRAM bound -> the request that compiled fails, the next one does not ---
    fake_ttnn.dram_bytes_per_bank = 10_000_000 + 2048 + arena._prog_cache_dram_bound_per_bank + 4096
    fake_ttnn.buffers = [LIVE, PROGRAM, (0xB00000, 50_000)]
    md.entries += 1
    check = lambda new: arena.assert_yield_accounting("m3a_batched_B2_K2048", live_ok, shape_key=(4096, 4096), prog_cache_grew=new, force_mem_view=True)
    for more in range(2):  # and so again for the next program
        try:
            arena.account_for_programs(sess, check)
            raise AssertionError("persistent prog-cache DRAM above bound did NOT raise!")
        except ta.PrefillMemoryError as e:
            assert "exceeded bound" in str(e), e
        for _ in range(2):
            sess._check_prog_cache_guard("execute_trace")  # the traces run again
            arena.account_for_programs(sess, check)
        fake_ttnn.dram_bytes_per_bank += 4096
        fake_ttnn.buffers.append((0xC00000 + 0x10000 * more, 4096))
        md.entries += 1
    print("  [option1] Rules 1-4 + 3 mutations PASSED (solo-live, L1-growth, inside-arena, bound)", flush=True)


def main() -> int:
    test_arena_capture_and_complete_accounting()
    test_shared_single_arena_6_persistent_traces()
    test_unlisted_live_tensor_raises_accounting_mismatch()
    test_l1_alloc_between_capture_and_prefill_raises()
    test_scratch_outside_arena_fails_capture()
    test_live_layout_records_scratch_near_the_trace_region()
    test_nothing_recorded_or_checked_raises()
    test_arena_holds_the_long_tier()
    test_solo_traces_are_guarded_like_batched_ones()
    test_graphs_are_compiled_for_the_l1_memory_of_the_capture()
    test_4chip_overlap_only_on_chip3_raises()
    test_no_swallowed_exceptions_in_trace_arena()
    test_dynamic_yield_policy_adapts_to_measured_step_ms()
    test_server_traced_yield_achieved_share_and_fallback()
    test_mutations_catch_guard_removals()
    test_option1_arena_only_prog_refresh_and_mutations()
    print("B7 TRACE ARENA CPU TESTS + 17 MUTATIONS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
