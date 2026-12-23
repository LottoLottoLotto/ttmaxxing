#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for `ttmx serve --fast-prefill`: one switch, every flag of the set on, each visible in /health.

Both ways to run a server are covered: the engine in the server's process, and behind the stdin/stdout protocol.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.request
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: F401  (installs the ttnn stub)

import ttmx.cli as cli
from ttmx.api.server import EngineClient, InProcessEngine, TTMXHTTPServer
from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.core.fast_prefill import FAST_PREFILL
from ttmx.models.nemochonk.adapter import NemoChonkAdapter
from ttmx.models.nemochonk.model import NemoChonkModelTT


class Fake(FakeModelAdapter):
    """A fake model that reports the flags of the real adapter."""

    def loaded_runtime_info(self) -> Dict[str, Any]:
        real = MagicMock()
        real.model.moe_device_topk = False
        return {"flags": NemoChonkAdapter.loaded_runtime_info(real)["flags"]}


def health(engine) -> Dict[str, Any]:
    srv = TTMXHTTPServer(("127.0.0.1", 0), engine, FakeTokenizer(), model_name="fake")
    srv.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/health", timeout=20.0) as resp:
            return json.loads(resp.read())
    finally:
        srv.shutdown()
        engine.close()


def behind_the_protocol() -> EngineClient:
    code = ("import sys; from ttmx.tests.test_fast_prefill_cpu import Fake; from ttmx.api.protocol import run_protocol_loop; "
            "run_protocol_loop(Fake(max_seq_len=4096), sys.stdin, sys.stdout)")
    return EngineClient([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, ready_timeout_s=60.0)


SHOWN = {  # what /health must say for the flags of the set, and without them
    "sparse_prefill": (True, False), "fused_wide_prefill": ("rows", "off"), "fused_gdp_prefill": (True, False),
    "expert_batch": (4, 0), "expert_rows": (True, False), "fused_ffn_act": (True, False), "fast_prefill": (True, False),
}


def serve(*flags: str, **env: str) -> Dict[str, Any]:
    """Start the server up to the point where it would listen; returns the flags that /health shows there."""
    seen: List[Dict[str, Any]] = []

    def listen(*a, **k) -> int:
        seen.append(health(InProcessEngine(Fake(max_seq_len=4096)))["flags"])
        if flags or env:  # the other cases take a new process each for nothing new
            assert health(behind_the_protocol())["flags"] == seen[-1]
        return 0

    clean = {k: v for k, v in os.environ.items() if not k.startswith("TTMX_")}
    with patch.dict(os.environ, {**clean, **env}, clear=True), patch.object(cli, "serve_in_process", listen):
        assert cli.main(["serve", "--backend", "fake", "--in-process", "--max-seq-len", "4096", *flags]) == 0
    return seen[0]


def test_switch() -> None:
    assert len(FAST_PREFILL) == len(SHOWN) - 1
    # run_container.sh passes every flag on, as "0" if it is not set
    off = {name: "0" for name in FAST_PREFILL}
    for env in ({}, off):
        for flags, which in ((("--fast-prefill",), 0), ((), 1)):
            info = serve(*flags, **env)
            got, want = {k: info[k] for k in SHOWN}, {k: v[which] for k, v in SHOWN.items()}
            assert got == want, (flags, got)
    one = serve(TTMX_SPARSE_PREFILL="1")
    assert one["sparse_prefill"] and not one["fast_prefill"], "one flag is not the whole set"


def test_workspace_is_never_allocated_under_a_trace() -> None:
    model = object.__new__(NemoChonkModelTT)
    model.md, model._sparse_prefill, model._session = MagicMock(), None, DeviceSession(fabric_config="stub")
    model._session._captured_traces["m3a_batched_B2_K2048"] = 1
    with patch("ttmx.models.nemochonk.model.SparsePrefillWorkspace") as build:
        try:
            model.sparse_prefill_workspace()
        except RuntimeError as e:
            assert "HARD GUARD" in str(e) and not build.called
        else:
            raise AssertionError("allocated while a trace is live")
        model._session._captured_traces.clear()
        first = model.sparse_prefill_workspace()
        model._session._captured_traces["m3a_batched_B2_K2048"] = 1
        assert model.sparse_prefill_workspace() is first and build.call_count == 1


def main() -> int:
    for test in (test_switch, test_workspace_is_never_allocated_under_a_trace):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
