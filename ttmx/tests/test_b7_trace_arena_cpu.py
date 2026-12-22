#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU fake-backend tests + mutations for B7 TraceScratchArena, live-at-yield guards,
mid-prefill membership fallback, and --concurrent-decode-share yield policy."""
from __future__ import annotations

import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

if "ttnn" not in sys.modules:
    sys.modules["ttnn"] = ModuleType("ttnn")

from ttmx.api.server import InProcessEngine
from ttmx.backend.fake import FakeModelAdapter
from ttmx.backend.ttnn import trace_arena as ta
from ttmx.core.interfaces import SamplingConfig, StepCmd, StepResult
from ttmx.core.scheduler import compute_yield_policy


class _FakeDeviceTensor:
    def __init__(self, addr: int, n_pages: int = 8, page_sz: int = 2048) -> None:
        self._addr = int(addr)
        self._n_pages = int(n_pages)
        self._page_sz = int(page_sz)
        self.deallocated = False

    def buffer_address(self) -> int:
        return self._addr

    def buffer_num_pages(self) -> int:
        return self._n_pages

    def buffer_aligned_page_size(self) -> int:
        return self._page_sz

    def deallocate(self, force: bool = True) -> None:
        self.deallocated = True


class _FakeMultiChipTensor:
    def __init__(self, chip_tensors: List[_FakeDeviceTensor]) -> None:
        self.chips = chip_tensors
        self.deallocated = False

    def deallocate(self, force: bool = True) -> None:
        self.deallocated = True
        for c in self.chips:
            c.deallocate(force)


class _FakeTTNN:
    """Minimal multi-chip (4-chip) fake ttnn module for TraceScratchArena CPU testing."""

    bfloat16 = "bfloat16"
    TILE_LAYOUT = "TILE_LAYOUT"
    BufferType = SimpleNamespace(DRAM="DRAM", L1="L1")

    def __init__(self, *, arena_addrs: Sequence[int], graph_nodes: List[dict], l1_bytes_per_bank: int = 0) -> None:
        self._arena_addrs = list(arena_addrs)
        self._graph_nodes = list(graph_nodes)
        self.l1_bytes_per_bank = int(l1_bytes_per_bank)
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
                return SimpleNamespace(total_bytes_allocated_per_bank=self._outer.l1_bytes_per_bank)

        self.graph = _Graph(self)
        self.device = _Device(self)

    def from_torch(self, tensor: torch.Tensor, **kwargs: Any) -> _FakeMultiChipTensor:
        self._from_torch_calls += 1
        # Arena size = 4 MiB/bank = 2048 pages/bank * 2048 B/page (8 banks -> 16384 total pages)
        return _FakeMultiChipTensor([_FakeDeviceTensor(a, n_pages=16384, page_sz=2048) for a in self._arena_addrs])

    def get_device_tensors(self, t: Any) -> List[_FakeDeviceTensor]:
        if isinstance(t, _FakeMultiChipTensor):
            return list(t.chips)
        return [t]


def _make_clean_arena() -> Tuple[ta.TraceScratchArena, _FakeTTNN]:
    # 4 chips, arena at [0x200000, 0x600000) per bank (4 MiB/bank)
    graph_nodes = [
        {"node_type": "buffer_allocate", "params": {"type": "DRAM", "address": 0x200000, "size": 8 * 4096}},
        {"node_type": "buffer_allocate", "params": {"type": "DRAM", "address": 0x210000, "size": 8 * 8192}},
        # Top trace command buffer region (>= 0xF0000000) must be ignored
        {"node_type": "buffer_allocate", "params": {"type": "DRAM", "address": 0xF8000000, "size": 8 * 65536}},
        {"node_type": "buffer_allocate", "params": {"type": "L1", "address": 0x10000, "size": 16384}},
    ]
    fake_ttnn = _FakeTTNN(arena_addrs=[0x200000, 0x200000, 0x200000, 0x200000], graph_nodes=graph_nodes, l1_bytes_per_bank=4096)
    arena = ta.TraceScratchArena(mesh_device=object(), ttnn_mod=fake_ttnn)
    return arena, fake_ttnn


def test_arena_capture_and_disjoint_4chips() -> None:
    arena, _ = _make_clean_arena()
    cap_called = [0]
    entry = arena.capture_with_arena("m3a_batched_B4_K2048", lambda: cap_called.__setitem__(0, 1))
    assert cap_called[0] == 1
    assert len(entry.dram_scratch_ranges) == 2
    assert len(entry.l1_scratch_ranges) == 1
    assert entry.placeholder is not None and not entry.placeholder.deallocated

    # Disjoint live tensors on all 4 chips pass
    live_ok = [
        ("streams[0]", _FakeMultiChipTensor([_FakeDeviceTensor(0x700000, 8, 2048) for _ in range(4)])),
        ("k3_bufs[2048].q_c", _FakeMultiChipTensor([_FakeDeviceTensor(0x800000, 8, 2048) for _ in range(4)])),
    ]
    arena.assert_live_disjoint("m3a_batched_B4_K2048", live_ok)
    arena.assert_l1_zero_delta(baseline_l1_per_bank=4096)

    # Release frees placeholder
    arena.release_all()
    assert entry.placeholder.deallocated
    assert not arena.entries


def test_scratch_outside_arena_fails_capture() -> None:
    # Scratch lands in an older fragmentation hole at 0x100000 (< arena_lo 0x200000)
    graph_nodes = [
        {"node_type": "buffer_allocate", "params": {"type": "DRAM", "address": 0x100000, "size": 8 * 4096}},
    ]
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
        assert "CAPTURE FAIL" in str(exc) and "outside arena" in str(exc), f"unexpected error: {exc}"
        assert released[0] is True


def test_live_at_yield_overlap_on_any_chip_raises() -> None:
    arena, _ = _make_clean_arena()
    arena.capture_with_arena("m3a_batched_B4_K2048", lambda: None)
    # Chips 0, 1, 3 are disjoint, but chip 2 overlaps scratch [0x210000, 0x212000)
    bad_tensor = _FakeMultiChipTensor([
        _FakeDeviceTensor(0x700000, 8, 2048),
        _FakeDeviceTensor(0x700000, 8, 2048),
        _FakeDeviceTensor(0x210800, 8, 2048),
        _FakeDeviceTensor(0x700000, 8, 2048),
    ])
    try:
        arena.assert_live_disjoint("m3a_batched_B4_K2048", [("streams[2]", bad_tensor)])
        raise AssertionError("Expected HARD GUARD on chip 2 overlap")
    except RuntimeError as exc:
        assert "HARD GUARD" in str(exc) and "chip=2" in str(exc) and "streams[2]" in str(exc), str(exc)


def test_mechanical_allocator_dump_extract_and_guard() -> None:
    arena, _ = _make_clean_arena()
    arena.capture_with_arena("m3a_batched_B4_K2048", lambda: None)
    # Simulate a prefill slice graph: one temp allocated+deallocated, one live stream remaining
    pf_nodes = [
        {"node_type": "buffer_allocate", "params": {"type": "DRAM", "address": 0x700000, "size": 8 * 16384}},
        {"node_type": "buffer_allocate", "params": {"type": "DRAM", "address": 0x750000, "size": 8 * 8192}},
        {"node_type": "buffer_deallocate", "params": {"address": 0x750000}},
        {"node_type": "buffer_allocate", "params": {"type": "L1", "address": 0x20000, "size": 4096}},
        {"node_type": "buffer_deallocate", "params": {"address": 0x20000}},
    ]
    live_dram, live_l1 = ta.extract_live_at_end(pf_nodes)
    assert live_dram == [(0x700000, 16384)]
    assert live_l1 == []
    arena.assert_live_ranges_disjoint("m3a_batched_B4_K2048", live_dram)

    # Now add a leaked live DRAM buffer overlapping [0x200000, 0x201000)
    try:
        arena.assert_live_ranges_disjoint("m3a_batched_B4_K2048", [(0x200400, 4096)])
        raise AssertionError("Expected HARD GUARD on mechanical dump overlap")
    except RuntimeError as exc:
        assert "HARD GUARD" in str(exc) and "overlaps recorded trace scratch" in str(exc)


def test_l1_nonzero_delta_raises() -> None:
    arena, fake_ttnn = _make_clean_arena()
    arena.capture_with_arena("m3a_batched_B4_K2048", lambda: None)
    fake_ttnn.l1_bytes_per_bank = 4096 + 8192  # Leaked 8 KiB/bank in L1
    try:
        arena.assert_l1_zero_delta(baseline_l1_per_bank=4096)
        raise AssertionError("Expected HARD GUARD on non-zero L1 delta")
    except RuntimeError as exc:
        assert "L1 live-at-yield delta is non-zero" in str(exc)


def test_yield_policy_and_clamping() -> None:
    b35, s35 = compute_yield_policy(0.35)
    b50, s50 = compute_yield_policy(0.50)
    b65, s65 = compute_yield_policy(0.65)
    assert b35 > b50 >= b65
    assert s35 == 1 and s50 == 1 and s65 >= 2
    # Clamping bounds
    assert compute_yield_policy(0.01) == compute_yield_policy(0.10)
    assert compute_yield_policy(0.99) == compute_yield_policy(0.85)


class _TracedYieldFakeAdapter(FakeModelAdapter):
    """Fake adapter supporting traced yield + configurable mid-prefill membership fallback."""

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
        finalize_to_decode: bool = False,
        use_solo_spec: bool = False,
        block_yield_cb=None,
        block_yield_budget_s: float = 0.045,
        full_prompt_ids=None,
        snapshot_cb=None,
    ) -> Tuple[int, Dict[str, Any]]:
        self.yield_cb_seen.append(block_yield_cb is not None)
        if block_yield_cb is not None:
            # Invoke two yields during this prefill chunk
            block_yield_cb()
            block_yield_cb()
        return super().prefill_chunk(
            slot, token_ids, start_pos, block_table, sampling,
            is_final=is_final, finalize_to_decode=finalize_to_decode,
            use_solo_spec=use_solo_spec, block_yield_cb=None,
            block_yield_budget_s=block_yield_budget_s,
            full_prompt_ids=full_prompt_ids, snapshot_cb=snapshot_cb,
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


def test_server_traced_yield_and_fallback_counter() -> None:
    # 1. Lone request: block_yield_cb must be None (lone-request path 100% untouched)
    ad_lone = _TracedYieldFakeAdapter(fallback_on_yield=False)
    eng_lone = InProcessEngine(ad_lone, total_slots=4, concurrent_decode_share=0.50)
    try:
        out = list(eng_lone.generate([10] * 128, 4, temperature=0.0, spec_k=0))
        assert any(k == "done" for k, _ in out)
        assert ad_lone.yield_cb_seen == [False], f"lone request should not yield: {ad_lone.yield_cb_seen}"
        assert eng_lone.mid_prefill_untraced_fallbacks == 0
    finally:
        eng_lone.close()

    # 2. Concurrent decoders + chunked prefill: traced yield executes plain_yield_traced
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

            t1 = threading.Thread(target=_run, args=("dec1", [1, 2, 3, 4], 40))
            t1.start()
            assert dec1_decoding.wait(timeout=5.0), "dec1 did not start decoding"
            t2 = threading.Thread(target=_run, args=("pf_long", [7] * 512, 8))
            t2.start()
            t1.join(timeout=10.0)
            t2.join(timeout=10.0)
            assert len(results.get("dec1", [])) == 40
            assert len(results.get("pf_long", [])) == 8
            assert "plain_yield_traced" in ad.seen_modes, f"expected plain_yield_traced in {ad.seen_modes}"
            if do_fb:
                assert eng.mid_prefill_untraced_fallbacks > 0, "expected mid_prefill_untraced_fallbacks > 0"
            else:
                assert eng.mid_prefill_untraced_fallbacks == 0
        finally:
            eng.close()


def test_mutations_catch_guard_removals() -> None:
    """Reviewer-required mutation tests: disabling each guard MUST cause its test to fail."""
    # Mutation 1: disable ranges_overlap -> test_live_at_yield_overlap_on_any_chip_raises must FAIL
    orig_overlap = ta.ranges_overlap
    try:
        ta.ranges_overlap = lambda a0, a_sz, b0, b_sz: False  # type: ignore[assignment]
        caught = False
        try:
            test_live_at_yield_overlap_on_any_chip_raises()
        except AssertionError:
            caught = True
        assert caught, "Mutation 1 NOT caught: disabling ranges_overlap did not fail overlap test!"
    finally:
        ta.ranges_overlap = orig_overlap

    # Mutation 2: disable arena containment check -> test_scratch_outside_arena_fails_capture must FAIL
    orig_extract = ta.extract_graph_allocs
    try:
        ta.extract_graph_allocs = lambda *a, **kw: ([], [])  # type: ignore[assignment]
        caught = False
        try:
            test_scratch_outside_arena_fails_capture()
        except AssertionError:
            caught = True
        assert caught, "Mutation 2 NOT caught: empty scratch ranges did not fail containment test!"
    finally:
        ta.extract_graph_allocs = orig_extract

    # Mutation 3: disable L1 check -> test_l1_nonzero_delta_raises must FAIL
    orig_l1 = ta.get_l1_allocated_per_bank
    try:
        ta.get_l1_allocated_per_bank = lambda *a, **kw: 0  # type: ignore[assignment]
        caught = False
        try:
            test_l1_nonzero_delta_raises()
        except AssertionError:
            caught = True
        assert caught, "Mutation 3 NOT caught: disabling L1 check did not fail L1 delta test!"
    finally:
        ta.get_l1_allocated_per_bank = orig_l1
    print("  [mutations] 3/3 guard-removal mutations CAUGHT", flush=True)


def main() -> int:
    test_arena_capture_and_disjoint_4chips()
    test_scratch_outside_arena_fails_capture()
    test_live_at_yield_overlap_on_any_chip_raises()
    test_mechanical_allocator_dump_extract_and_guard()
    test_l1_nonzero_delta_raises()
    test_yield_policy_and_clamping()
    test_server_traced_yield_and_fallback_counter()
    test_mutations_catch_guard_removals()
    print("B7 TRACE ARENA CPU TESTS + 3 MUTATIONS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
