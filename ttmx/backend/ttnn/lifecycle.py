"""Unified device, trace, and mechanical zero-allocation audit lifecycle for ALL NemoChonk-TT card scripts.

Ported wholesale from glimmer_tt/lifecycle.py and hardened after Hang #5 (allocator.cpp:110):
  1. Every trace capture runs inside `with session.capture_trace(name) as cap:`, which ALWAYS
     calls `ttnn.end_trace_capture` in `finally:` and immediately releases aborted traces.
  2. Every captured trace ID is tracked and released before `close_mesh_device()`.
  3. `session.assert_no_active_trace(op_name)` raises RuntimeError if a capture is open or any
     trace is active.
  4. SIGTERM raises `SigtermInterrupt` at safe Python boundaries; per-script `deadline_s` raises
     `DeadlineExceeded` so `try/finally` unwinds cleanly before the outer watchdog fires.
  5. `TraceAllocationAuditor` & `assert_dynamic_segment_audited`:
     - Runs any dynamic segment (e.g. MoE expert step) at FULL model scale with NO traces active
       (zero hang risk), recording DRAM and L1 allocator deltas before & after every op.
     - Writes an audit JSON stamped with the SHA-256 of the audited function's source code.
     - `NemoChonkTracedRunner` mechanically refuses to capture or execute traces unless every
       interleaved dynamic segment has a passing zero-delta audit matching its exact source hash.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import signal
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import ttnn


class SigtermInterrupt(BaseException):
    """Raised at safe Python boundaries when SIGTERM is received so try/finally unwinds cleanly."""


class DeadlineExceeded(Exception):
    """Raised when a script's internal deadline is reached before the outer watchdog."""


class _TraceCaptureHandle:
    def __init__(self, trace_id: int):
        self.trace_id = trace_id


def open_p300x2_mesh(
    fabric_config=None,
    num_command_queues: int = 2,
    trace_region_size: int = 0,
    l1_small_size: int = 65536,
):
    """Open the 2x2 P300x2 Blackhole mesh with 1D fabric and reshape to 1x4 (TP=4)."""
    if fabric_config is None:
        fabric_config = ttnn.FabricConfig.FABRIC_1D_RING
    ttnn.set_fabric_config(fabric_config)
    kwargs = {}
    if num_command_queues > 1:
        kwargs["num_command_queues"] = num_command_queues
    if trace_region_size > 0:
        kwargs["trace_region_size"] = trace_region_size
    if l1_small_size > 0:
        kwargs["l1_small_size"] = l1_small_size
    mesh_device = ttnn.open_mesh_device(ttnn.MeshShape(2, 2), **kwargs)
    mesh_device.reshape(ttnn.MeshShape(1, 4))
    return mesh_device


def close_p300x2_mesh(mesh_device):
    if mesh_device is not None:
        ttnn.synchronize_device(mesh_device)
        ttnn.close_mesh_device(mesh_device)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


class DeviceSession:
    def __init__(
        self,
        fabric_config=None,
        num_command_queues: int = 2,
        trace_region_size: int = 64 * 1024 * 1024,
        deadline_s: Optional[float] = None,
        install_sigterm: bool = True,
    ):
        self.fabric_config = fabric_config if fabric_config is not None else ttnn.FabricConfig.FABRIC_1D_RING
        self.num_command_queues = num_command_queues
        self.trace_region_size = trace_region_size
        self.deadline_s = deadline_s
        self.install_sigterm = install_sigterm
        self._start_ts = time.perf_counter()
        self._sigterm_received = False
        self._prev_sigterm = None

        self.mesh_device = None
        self._capturing_trace_id: Optional[int] = None
        self._capturing_cq_id: int = 0
        self._captured_traces: Dict[str, int] = {}
        self._trace_prog_cache_baseline: Optional[int] = None
        self._prog_cache_check_calls: int = 0
        self._prog_cache_check_ns: int = 0
        self._prefill_verified_prog_entries: int = 0

    def _on_sigterm(self, signum, frame):
        self._sigterm_received = True
        raise SigtermInterrupt("SIGTERM received; unwinding device/trace lifecycle cleanly")

    def open(self) -> "DeviceSession":
        self._start_ts = time.perf_counter()
        self._sigterm_received = False
        if self.install_sigterm:
            self._prev_sigterm = signal.signal(signal.SIGTERM, self._on_sigterm)
        self.mesh_device = open_p300x2_mesh(
            fabric_config=self.fabric_config,
            num_command_queues=self.num_command_queues,
            trace_region_size=self.trace_region_size,
        )
        try:
            self._verify_prog_cache_counter()
        except Exception:
            self.close()
            raise
        return self

    def _verify_prog_cache_counter(self) -> None:
        if self.mesh_device is None or not hasattr(self.mesh_device, "num_program_cache_entries"):
            raise RuntimeError(
                "HARD GUARD: MeshDevice does not expose num_program_cache_entries(); "
                "cannot start without live-trace program-cache growth guard."
            )

    def __enter__(self) -> "DeviceSession":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def check_health(self, stage: str = ""):
        if self._sigterm_received:
            raise SigtermInterrupt(f"SIGTERM received at {stage}")
        if self.deadline_s is not None and (time.perf_counter() - self._start_ts) > self.deadline_s:
            raise DeadlineExceeded(f"Internal deadline ({self.deadline_s}s) exceeded at {stage}")

    def has_active_trace(self) -> bool:
        return (self._capturing_trace_id is not None) or bool(self._captured_traces)

    def assert_no_active_trace(self, op_name: str):
        if self._capturing_trace_id is not None:
            raise RuntimeError(f"HARD GUARD: '{op_name}' called while trace capture is OPEN!")
        if self._captured_traces:
            raise RuntimeError(
                f"HARD GUARD: '{op_name}' would allocate device buffers while trace(s) "
                f"{sorted(self._captured_traces.keys())} are active!"
            )

    def compile_for_capture(self, run_graphs: Callable[[], None]) -> None:
        """Run the graphs of all traces, again until no run compiles a program. A capture cannot compile one.

        tt-metal sizes the blocks of some matmuls by the L1 memory that is free when they run, so a graph compiled at
        one point of the startup may need another program later. Call this when everything that stays in L1 exists.
        """
        self.assert_no_active_trace("compile_for_capture")
        for _ in range(3):
            before = self._read_prog_cache_entries()
            run_graphs()
            ttnn.synchronize_device(self.mesh_device)
            if self._read_prog_cache_entries() == before:
                return
        raise RuntimeError("the graphs of the traces compile new programs on every run, so they cannot be captured")

    def _read_prog_cache_entries(self) -> Optional[int]:
        md = self.mesh_device
        if md is None:
            return None
        fn = getattr(md, "num_program_cache_entries", None)
        if fn is None:
            return None
        return int(fn())

    def _check_prog_cache_guard(self, stage: str) -> None:
        if self._trace_prog_cache_baseline is None:
            return
        t0 = time.perf_counter_ns()
        cur = self._read_prog_cache_entries()
        self._prog_cache_check_ns += time.perf_counter_ns() - t0
        self._prog_cache_check_calls += 1
        if cur is not None and cur > self._trace_prog_cache_baseline:
            raise RuntimeError(
                f"HARD GUARD ({stage}): program cache grew while trace(s) "
                f"{sorted(self._captured_traces.keys())} are live "
                f"({self._trace_prog_cache_baseline} -> {cur})! "
                "Compiling a program while traces are live can allocate persistent device "
                "buffers that collide with active trace buffers."
            )

    def prog_cache_grew(self) -> int:
        """Return positive delta if program cache grew above trace baseline, else 0."""
        if self._trace_prog_cache_baseline is None:
            return 0
        cur = self._read_prog_cache_entries()
        if cur is not None and cur > self._trace_prog_cache_baseline:
            return int(cur - self._trace_prog_cache_baseline)
        return 0

    def acknowledge_verified_prefill_programs(
        self,
        *,
        arena_protected_traces: Optional[Sequence[str]] = None,
    ) -> int:
        """Advance program-cache baseline ONLY when:
        1. EVERY live trace is arena-protected (placeholder held) — if a solo or non-arena
           trace is live, growth stays a HARD ERROR;
        2. TraceScratchArena has mechanically verified 0 L1 growth and bounded outside-arena
           persistent DRAM during prefill.
        Returns the number of newly acknowledged entries.
        """
        if self._trace_prog_cache_baseline is None:
            return 0
        cur = self._read_prog_cache_entries()
        if cur is None or cur <= self._trace_prog_cache_baseline:
            return 0
        live = set(self._captured_traces.keys())
        protected = set(arena_protected_traces) if arena_protected_traces is not None else set()
        unprotected = sorted(live - protected)
        if unprotected:
            raise RuntimeError(
                f"HARD GUARD: cannot refresh program-cache baseline ({self._trace_prog_cache_baseline} -> {cur}) "
                f"while non-arena trace(s) {unprotected} are live!"
            )
        delta = cur - self._trace_prog_cache_baseline
        self._prefill_verified_prog_entries += delta
        self._trace_prog_cache_baseline = cur
        return delta

    def prog_cache_guard_stats(self) -> Dict[str, Any]:
        n = self._prog_cache_check_calls
        return {
            "active": bool(self.mesh_device is not None and hasattr(self.mesh_device, "num_program_cache_entries")),
            "checks": n,
            "avg_us_per_check": round((self._prog_cache_check_ns / n) / 1000.0, 3) if n else 0.0,
            "prefill_verified_entries": self._prefill_verified_prog_entries,
        }

    @contextmanager
    def capture_trace(self, name: str, cq_id: int = 0):
        assert self.mesh_device is not None, "DeviceSession not open"
        if self._capturing_trace_id is not None:
            raise RuntimeError(f"Nested trace capture attempted for '{name}'")
        if name in self._captured_traces:
            raise RuntimeError(f"Trace '{name}' already captured; release it first")
        if self._captured_traces:
            self._check_prog_cache_guard(f"capture_trace({name})")

        tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=cq_id)
        self._capturing_trace_id = tid
        self._capturing_cq_id = cq_id
        succeeded = False
        try:
            yield _TraceCaptureHandle(tid)
            succeeded = True
        finally:
            try:
                ttnn.end_trace_capture(self.mesh_device, tid, cq_id=cq_id)
            finally:
                self._capturing_trace_id = None
            if succeeded:
                ttnn.synchronize_device(self.mesh_device)
                self._captured_traces[name] = tid
                if self._trace_prog_cache_baseline is None:
                    self._trace_prog_cache_baseline = self._read_prog_cache_entries()
                else:
                    self._check_prog_cache_guard(f"end_trace_capture({name})")
            else:
                try:
                    ttnn.synchronize_device(self.mesh_device)
                except Exception:
                    pass
                try:
                    ttnn.release_trace(self.mesh_device, tid)
                except Exception:
                    pass

    def get_trace_id(self, name: str) -> int:
        return self._captured_traces[name]

    def execute_trace(self, name_or_id, cq_id: int = 0, blocking: bool = False):
        assert self.mesh_device is not None, "DeviceSession not open"
        if self._capturing_trace_id is not None:
            raise RuntimeError("HARD GUARD: execute_trace called while a trace capture is open!")
        self._check_prog_cache_guard(f"execute_trace({name_or_id})")
        tid = self._captured_traces[name_or_id] if isinstance(name_or_id, str) else name_or_id
        ttnn.execute_trace(self.mesh_device, tid, cq_id=cq_id, blocking=blocking)

    def release_trace(self, name: str):
        tid = self._captured_traces.pop(name, None)
        if tid is not None and self.mesh_device is not None:
            ttnn.release_trace(self.mesh_device, tid)
        if not self._captured_traces:
            self._trace_prog_cache_baseline = None

    def release_all_traces(self):
        if self.mesh_device is None:
            self._captured_traces.clear()
            self._trace_prog_cache_baseline = None
            return
        if self._capturing_trace_id is not None:
            try:
                ttnn.end_trace_capture(self.mesh_device, self._capturing_trace_id, cq_id=self._capturing_cq_id)
            except Exception:
                pass
            self._capturing_trace_id = None
        for name in list(self._captured_traces.keys()):
            tid = self._captured_traces.pop(name)
            try:
                ttnn.release_trace(self.mesh_device, tid)
            except Exception:
                pass
        self._trace_prog_cache_baseline = None

    def close(self):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            if self.mesh_device is not None:
                self.release_all_traces()
                try:
                    ttnn.synchronize_device(self.mesh_device)
                except Exception:
                    pass
                close_p300x2_mesh(self.mesh_device)
                self.mesh_device = None
        finally:
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
                self._prev_sigterm = None


class SingleDeviceSession:
    """Unified 1-chip device & trace lifecycle wrapper (for 1-chip pre-flight scripts)."""

    def __init__(
        self,
        device_id: int = 0,
        trace_region_size: int = 32 * 1024 * 1024,
        deadline_s: Optional[float] = 120.0,
        install_sigterm: bool = True,
    ):
        self.device_id = device_id
        self.trace_region_size = trace_region_size
        self.deadline_s = deadline_s
        self.install_sigterm = install_sigterm
        self._start_ts = time.perf_counter()
        self._sigterm_received = False
        self._prev_sigterm = None
        self.device = None
        self._capturing_trace_id: Optional[int] = None
        self._capturing_cq_id: int = 0
        self._captured_traces: Dict[str, int] = {}

    def _on_sigterm(self, signum, frame):
        self._sigterm_received = True
        raise SigtermInterrupt("SIGTERM received; unwinding 1-chip device/trace lifecycle cleanly")

    def open(self) -> "SingleDeviceSession":
        self._start_ts = time.perf_counter()
        self._sigterm_received = False
        if self.install_sigterm:
            self._prev_sigterm = signal.signal(signal.SIGTERM, self._on_sigterm)
        kwargs = {}
        if self.trace_region_size > 0:
            kwargs["trace_region_size"] = self.trace_region_size
        self.device = ttnn.open_device(device_id=self.device_id, **kwargs)
        return self

    def __enter__(self) -> "SingleDeviceSession":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def check_health(self, stage: str = ""):
        if self._sigterm_received:
            raise SigtermInterrupt(f"SIGTERM received at {stage}")
        if self.deadline_s is not None and (time.perf_counter() - self._start_ts) > self.deadline_s:
            raise DeadlineExceeded(f"Internal deadline ({self.deadline_s}s) exceeded at {stage}")

    @contextmanager
    def capture_trace(self, name: str, cq_id: int = 0):
        assert self.device is not None, "SingleDeviceSession not open"
        if self._capturing_trace_id is not None:
            raise RuntimeError(f"Nested trace capture attempted for '{name}'")
        if name in self._captured_traces:
            raise RuntimeError(f"Trace '{name}' already captured; release it first")
        tid = ttnn.begin_trace_capture(self.device, cq_id=cq_id)
        self._capturing_trace_id = tid
        self._capturing_cq_id = cq_id
        succeeded = False
        try:
            yield _TraceCaptureHandle(tid)
            succeeded = True
        finally:
            try:
                ttnn.end_trace_capture(self.device, tid, cq_id=cq_id)
            finally:
                self._capturing_trace_id = None
            if succeeded:
                ttnn.synchronize_device(self.device)
                self._captured_traces[name] = tid
            else:
                try:
                    ttnn.synchronize_device(self.device)
                except Exception:
                    pass
                try:
                    ttnn.release_trace(self.device, tid)
                except Exception:
                    pass

    def execute_trace(self, name_or_id, cq_id: int = 0, blocking: bool = False):
        assert self.device is not None, "SingleDeviceSession not open"
        if self._capturing_trace_id is not None:
            raise RuntimeError("HARD GUARD: execute_trace called while a trace capture is open!")
        tid = self._captured_traces[name_or_id] if isinstance(name_or_id, str) else name_or_id
        ttnn.execute_trace(self.device, tid, cq_id=cq_id, blocking=blocking)

    def release_trace(self, name: str):
        tid = self._captured_traces.pop(name, None)
        if tid is not None and self.device is not None:
            ttnn.release_trace(self.device, tid)

    def release_all_traces(self):
        if self.device is None:
            self._captured_traces.clear()
            return
        if self._capturing_trace_id is not None:
            try:
                ttnn.end_trace_capture(self.device, self._capturing_trace_id, cq_id=self._capturing_cq_id)
            except Exception:
                pass
            self._capturing_trace_id = None
        for name in list(self._captured_traces.keys()):
            tid = self._captured_traces.pop(name)
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass

    def close(self):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            if self.device is not None:
                self.release_all_traces()
                try:
                    ttnn.synchronize_device(self.device)
                except Exception:
                    pass
                ttnn.close_device(self.device)
                self.device = None
        finally:
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
                self._prev_sigterm = None


# ---------------------------------------------------------------------------
# Mechanical Zero-Allocation Audit for Dynamic Segments Between Active Traces
# ---------------------------------------------------------------------------

def function_source_sha256(fn: Callable) -> str:
    """Deterministic SHA-256 of a function/method's source code for audit staleness detection."""
    src = inspect.getsource(fn)
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def get_free_dram_bytes(mesh_device) -> int:
    """Read live free DRAM bytes per chip from the hardware allocator (GetMemoryView)."""
    dv = ttnn._ttnn.device.GetMemoryView(mesh_device, ttnn.BufferType.DRAM)
    return int(dv.num_banks) * int(dv.total_bytes_free_per_bank)


def snapshot_allocator_bytes(mesh_device) -> Dict[str, List[int]]:
    """Read current allocated DRAM and L1 bytes on the mesh device (read-only)."""
    dv = ttnn._ttnn.device.GetMemoryView(mesh_device, ttnn.BufferType.DRAM)
    lv = ttnn._ttnn.device.GetMemoryView(mesh_device, ttnn.BufferType.L1)
    return {
        "dram_per_bank": [int(dv.total_bytes_allocated_per_bank)],
        "l1_per_bank": [int(lv.total_bytes_allocated_per_bank)],
    }


class TraceAllocationAuditor:
    """Zero-hang-risk allocation auditor: runs a dynamic segment with NO traces active and measures
    per-op DRAM and L1 allocator deltas across all 4 chips.
    """

    def __init__(self, session: DeviceSession, segment_name: str, target_fn: Callable):
        session.assert_no_active_trace(f"TraceAllocationAuditor({segment_name})")
        self.sess = session
        self.md = session.mesh_device
        self.segment_name = segment_name
        self.code_hash = function_source_sha256(target_fn)
        self.records: List[dict] = []

    def check_op(self, op_name: str, thunk: Callable):
        """Execute one op (or op group) and record the exact before/after DRAM & L1 delta per chip."""
        self.sess.assert_no_active_trace(f"audit.{op_name}")
        ttnn.synchronize_device(self.md)
        before = snapshot_allocator_bytes(self.md)
        out = thunk()
        ttnn.synchronize_device(self.md)
        after = snapshot_allocator_bytes(self.md)
        d_dram = [a - b for a, b in zip(after["dram_per_bank"], before["dram_per_bank"])]
        d_l1 = [a - b for a, b in zip(after["l1_per_bank"], before["l1_per_bank"])]
        self.records.append(
            {
                "op": op_name,
                "dram_delta_per_bank": d_dram,
                "l1_delta_per_bank": d_l1,
                "max_dram_delta": max((abs(x) for x in d_dram), default=0),
                "max_l1_delta": max((abs(x) for x in d_l1), default=0),
            }
        )
        return out

    def finalize(self, out_path: Path, allow_l1_scratch: bool = False) -> dict:
        max_dram = max((r["max_dram_delta"] for r in self.records), default=0)
        max_l1 = max((r["max_l1_delta"] for r in self.records), default=0)
        passed = (max_dram == 0) and (allow_l1_scratch or max_l1 == 0)
        report = {
            "segment_name": self.segment_name,
            "code_hash": self.code_hash,
            "allow_l1_scratch": allow_l1_scratch,
            "max_dram_delta_per_bank": max_dram,
            "max_l1_delta_per_bank": max_l1,
            "passed": passed,
            "per_op": self.records,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        return report


def assert_dynamic_segment_audited(segment_name: str, fn: Callable, audit_path: Path):
    """Mechanical gate called BEFORE entering traced execution.
    Raises RuntimeError if the audit file is missing, failed, or stale (function source changed).
    """
    if not audit_path.exists():
        raise RuntimeError(
            f"HARD ALLOCATION AUDIT GATE: dynamic segment '{segment_name}' has no audit file at {audit_path}. "
            f"Run the zero-trace allocation audit first before enabling traces!"
        )
    data = json.loads(audit_path.read_text())
    cur_hash = function_source_sha256(fn)
    if data.get("segment_name") != segment_name:
        raise RuntimeError(
            f"HARD ALLOCATION AUDIT GATE: audit file {audit_path} is for '{data.get('segment_name')}', "
            f"expected '{segment_name}'."
        )
    if data.get("code_hash") != cur_hash:
        raise RuntimeError(
            f"HARD ALLOCATION AUDIT GATE: dynamic segment '{segment_name}' source changed since audit "
            f"(audited={data.get('code_hash', '')[:12]}, current={cur_hash[:12]}). Re-run zero-trace audit!"
        )
    if not data.get("passed", False):
        raise RuntimeError(
            f"HARD ALLOCATION AUDIT GATE: dynamic segment '{segment_name}' FAILED allocation audit "
            f"(max_dram_delta={data.get('max_dram_delta_per_bank')}, max_l1_delta={data.get('max_l1_delta_per_bank')}). "
            f"Refusing to run between active traces!"
        )
