#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU fake-backend tests + mutation check for DeviceSession live-trace program-cache growth guard."""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class _FakeMeshDevice:
    def __init__(self, initial_entries: int = 100) -> None:
        self._entries = int(initial_entries)

    def num_program_cache_entries(self) -> int:
        return self._entries

    def compile_new_program(self, n: int = 1) -> None:
        self._entries += int(n)


def _install_fake_ttnn() -> types.ModuleType:
    fake = types.ModuleType("ttnn")
    fake._next_tid = 1
    fake.FabricConfig = types.SimpleNamespace(FABRIC_1D_RING="FABRIC_1D_RING")

    def begin_trace_capture(md, cq_id=0):
        tid = fake._next_tid
        fake._next_tid += 1
        return tid

    def end_trace_capture(md, tid, cq_id=0):
        pass

    def execute_trace(md, tid, cq_id=0, blocking=False):
        pass

    def release_trace(md, tid):
        pass

    def synchronize_device(md):
        pass

    fake.begin_trace_capture = begin_trace_capture
    fake.end_trace_capture = end_trace_capture
    fake.execute_trace = execute_trace
    fake.release_trace = release_trace
    fake.synchronize_device = synchronize_device
    sys.modules["ttnn"] = fake
    return fake


def _make_session(initial_entries: int = 100):
    if "ttnn" not in sys.modules:
        _install_fake_ttnn()
    import ttmx.backend.ttnn.lifecycle as lc

    sess = lc.DeviceSession(install_sigterm=False)
    sess.mesh_device = _FakeMeshDevice(initial_entries=initial_entries)
    return sess, lc


def test_normal_trace_lifecycle_and_release_reset() -> None:
    sess, _ = _make_session(100)
    md = sess.mesh_device
    # Warmup compiles BEFORE any trace is captured -> allowed
    md.compile_new_program(5)
    with sess.capture_trace("verify_m2_short"):
        pass
    assert sess._trace_prog_cache_baseline == 105
    with sess.capture_trace("verify_m4_short"):
        pass
    sess.execute_trace("verify_m2_short")
    sess.execute_trace("verify_m4_short")
    # Release all traces -> baseline resets -> compiling new program is allowed again
    sess.release_all_traces()
    assert sess._trace_prog_cache_baseline is None
    md.compile_new_program(3)
    with sess.capture_trace("batched_B4_K2048"):
        pass
    assert sess._trace_prog_cache_baseline == 108
    sess.execute_trace("batched_B4_K2048")
    stats = sess.prog_cache_guard_stats()
    assert stats["checks"] >= 4
    print(f"  [PASS] normal trace lifecycle & release reset (stats={stats})")


def test_compile_while_trace_live_raises_on_execute() -> None:
    sess, _ = _make_session(200)
    md = sess.mesh_device
    with sess.capture_trace("decode_m1_short"):
        pass
    # Simulate an untraced op compiling a new program while decode_m1_short is live
    md.compile_new_program(1)
    raised = False
    try:
        sess.execute_trace("decode_m1_short")
    except RuntimeError as exc:
        assert "program cache grew" in str(exc) and "200 -> 201" in str(exc)
        raised = True
    assert raised, "execute_trace MUST raise when program cache grew while traces are live!"
    print("  [PASS] compile while trace live raises HARD GUARD on execute_trace")


def test_compile_between_captures_raises_on_next_capture() -> None:
    """Reproduces the spec_runner.py:982-990 bug class (eager compile for M=4 after M=2 captured)."""
    sess, _ = _make_session(300)
    md = sess.mesh_device
    with sess.capture_trace("verify_m2_short"):
        pass
    # Simulate un-hoisted M=4 eager warmup compiling a new program while verify_m2_short is live
    md.compile_new_program(2)
    raised = False
    try:
        with sess.capture_trace("verify_m4_short"):
            pass
    except RuntimeError as exc:
        assert "program cache grew" in str(exc) and "300 -> 302" in str(exc)
        raised = True
    assert raised, "capture_trace MUST raise when program cache grew since first trace was captured!"
    print("  [PASS] compile between captures (spec_runner M=2/M=4 class) raises HARD GUARD")


def test_mutation_removing_guard_fails_tests() -> None:
    """Mutation check: disabling _check_prog_cache_guard MUST cause both compile-under-trace tests to fail."""
    sess, lc = _make_session(400)
    orig = lc.DeviceSession._check_prog_cache_guard
    try:
        lc.DeviceSession._check_prog_cache_guard = lambda self, stage: None  # type: ignore[method-assign]
        m1_caught = False
        try:
            test_compile_while_trace_live_raises_on_execute()
        except AssertionError:
            m1_caught = True
        assert m1_caught, "Mutation M1 (disable guard on execute_trace) was NOT caught!"

        m2_caught = False
        try:
            test_compile_between_captures_raises_on_next_capture()
        except AssertionError:
            m2_caught = True
        assert m2_caught, "Mutation M2 (disable guard on capture_trace) was NOT caught!"
    finally:
        lc.DeviceSession._check_prog_cache_guard = orig  # type: ignore[method-assign]
    print("  [PASS] mutation check: disabling guard causes both compile-under-trace tests to fail")


def test_missing_counter_raises_on_session_open() -> None:
    """Real device without num_program_cache_entries() MUST raise at DeviceSession.open()."""
    if "ttnn" not in sys.modules:
        _install_fake_ttnn()
    import ttmx.backend.ttnn.lifecycle as lc

    class _NoCounterDevice:
        pass

    orig_open = lc.open_p300x2_mesh
    orig_close = lc.close_p300x2_mesh
    closed = [False]
    try:
        lc.open_p300x2_mesh = lambda **kw: _NoCounterDevice()
        lc.close_p300x2_mesh = lambda md: closed.__setitem__(0, True)
        sess = lc.DeviceSession(install_sigterm=False)
        raised = False
        try:
            sess.open()
        except RuntimeError as exc:
            assert "num_program_cache_entries" in str(exc)
            raised = True
        assert raised, "DeviceSession.open() MUST raise when num_program_cache_entries is missing!"
        assert closed[0], "DeviceSession.open() must close mesh cleanly when guard verification fails"
    finally:
        lc.open_p300x2_mesh = orig_open
        lc.close_p300x2_mesh = orig_close
    print("  [PASS] missing num_program_cache_entries() raises HARD GUARD on DeviceSession.open()")


if __name__ == "__main__":
    test_normal_trace_lifecycle_and_release_reset()
    test_compile_while_trace_live_raises_on_execute()
    test_compile_between_captures_raises_on_next_capture()
    test_missing_counter_raises_on_session_open()
    test_mutation_removing_guard_fails_tests()
    print("ALL TRACE PROGRAM-CACHE GUARD CPU TESTS + MUTATION PASSED")
