#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for `ttmx serve --fast-prefill` and `--fast-decode`: one switch, every flag of the set on, each visible in /health.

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
from ttmx.core.fast_prefill import SERVE_DECODE, SERVE_PREFILL, enable_fast_prefill
from ttmx.models.nemochonk.adapter import NemoChonkAdapter, env_flag
from ttmx.models.nemochonk.model import NemoChonkModelTT


class Fake(FakeModelAdapter):
    """A fake model that reports the flags of the real adapter."""

    def loaded_runtime_info(self) -> Dict[str, Any]:
        real = MagicMock()
        real.model.moe_device_topk, real.l1_scores = False, {"rows": 0}
        real.runner.coupled_drafts = env_flag("TTMX_COUPLED_DRAFTS")
        real._lanes = object() if env_flag("TTMX_PACK_LANES") else None
        real._batched.use_minp = env_flag("TTMX_BATCHED_MINP")
        real._batched.use_fused_append = env_flag("TTMX_FUSED_KV_APPEND")
        real._batched.drafts = object() if env_flag("TTMX_BATCHED_MTP") else None
        real._traced_prefill = MagicMock(live=True) if env_flag("TTMX_TRACED_PREFILL") else None
        real._group_prefill = MagicMock(live=True) if real._traced_prefill and env_flag("TTMX_GROUP_PREFILL") else None
        return {"flags": NemoChonkAdapter.loaded_runtime_info(real)["flags"]}


def health(engine) -> Dict[str, Any]:
    srv = TTMXHTTPServer(("127.0.0.1", 0), engine, FakeTokenizer(), model_name="fake")
    srv.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/health", timeout=60.0) as resp:
            return json.loads(resp.read())
    finally:
        srv.shutdown()
        engine.close()


def behind_the_protocol() -> EngineClient:
    code = ("import sys; from ttmx.tests.test_fast_prefill_cpu import Fake; from ttmx.api.protocol import run_protocol_loop; "
            "run_protocol_loop(Fake(max_seq_len=4096), sys.stdin, sys.stdout)")
    return EngineClient([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, ready_timeout_s=60.0)


SHOWN_PREFILL = {  # what /health must say for the prefill flags, on and off
    "fused_wide_prefill": ("rows", "off"), "fused_gdp_prefill": (True, False),
    "expert_batch": (4, 0), "expert_rows": (True, False), "fused_ffn_act": (True, False), "fast_prefill": (True, False),
    "traced_prefill": (True, False), "group_prefill": (True, False),
}
SHOWN_DECODE = {  # what /health must say for the decode flags, on and off
    "batched_minp": (True, False), "pack_lanes": (True, False),
    "fused_kv_append": (True, False), "row_pool": (True, False), "coupled_drafts": (True, False), "batched_mtp": (True, False),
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


def test_number_of_slots() -> None:
    for slots in (0, 9):
        try:
            NemoChonkAdapter(model_dir="none", stock_cache="none", k1_cache="none", max_slots=slots)
        except ValueError as exc:
            assert "1 to 8 users" in str(exc), exc
        else:
            raise AssertionError(f"started with {slots} slots")


def test_switch() -> None:
    assert len(SERVE_PREFILL) == len(SHOWN_PREFILL) - 1
    assert len(SERVE_DECODE) == len(SHOWN_DECODE)
    # Default: all prefill and decode flags are ON
    default = serve()
    assert {k: default[k] for k in SHOWN_PREFILL} == {k: v[0] for k, v in SHOWN_PREFILL.items()}, default
    assert {k: default[k] for k in SHOWN_DECODE} == {k: v[0] for k, v in SHOWN_DECODE.items()}, default

    # --no-fast-prefill turns off all prefill flags (decode stays on); --no-fast-decode turns off all decode flags
    no_pf = serve("--no-fast-prefill")
    assert {k: no_pf[k] for k in SHOWN_PREFILL} == {k: v[1] for k, v in SHOWN_PREFILL.items()}, no_pf
    assert {k: no_pf[k] for k in SHOWN_DECODE} == {k: v[0] for k, v in SHOWN_DECODE.items()}, no_pf
    no_dec = serve("--no-fast-decode")
    assert {k: no_dec[k] for k in SHOWN_PREFILL} == {k: v[0] for k, v in SHOWN_PREFILL.items()}, no_dec
    assert {k: no_dec[k] for k in SHOWN_DECODE} == {k: v[1] for k, v in SHOWN_DECODE.items()}, no_dec

    # Explicit --fast-prefill / --fast-decode override "0" in env; explicit "0" in env overrides the default
    off_pf = {name: "0" for name in SERVE_PREFILL}
    off_dec = {name: "0" for name in SERVE_DECODE}
    forced_pf = serve("--fast-prefill", **off_pf)
    assert {k: forced_pf[k] for k in SHOWN_PREFILL} == {k: v[0] for k, v in SHOWN_PREFILL.items()}, forced_pf
    env_off = serve(**off_pf, **off_dec)
    assert {k: env_off[k] for k in SHOWN_PREFILL} == {k: v[1] for k, v in SHOWN_PREFILL.items()}, env_off
    assert {k: env_off[k] for k in SHOWN_DECODE} == {k: v[1] for k, v in SHOWN_DECODE.items()}, env_off

    # Individual env var can turn off a single flag while keeping the rest on
    one_pf = serve(TTMX_FUSED_GDP_PREFILL="0")
    assert not one_pf["fused_gdp_prefill"] and not one_pf["fast_prefill"] and one_pf["fused_ffn_act"], one_pf
    one_dec = serve(TTMX_BATCHED_MINP="0")
    assert not one_dec["batched_minp"] and one_dec["pack_lanes"] and one_dec["coupled_drafts"], one_dec
    assert serve(TTMX_ROW_POOL="0") == {**default, "row_pool": False}
    no_drafts = serve(TTMX_BATCHED_MTP="0", TTMX_TRACED_PREFILL="0")
    assert no_drafts == {**default, "batched_mtp": False, "traced_prefill": False, "group_prefill": False}, no_drafts
    no_groups = serve(TTMX_GROUP_PREFILL="0")
    assert no_groups == {**default, "group_prefill": False}, no_groups


def test_traces_do_not_change_the_memory_reserve() -> None:
    clean = {k: v for k, v in os.environ.items() if not k.startswith("TTMX_")}
    with patch.dict(os.environ, clean, clear=True):
        plain = NemoChonkAdapter._prefill_reserve_bytes()
        enable_fast_prefill()  # as the card checks do
        assert "TTMX_TRACED_PREFILL" not in os.environ and "TTMX_GROUP_PREFILL" not in os.environ
        for value in ("0", "1"):
            os.environ["TTMX_TRACED_PREFILL"] = os.environ["TTMX_GROUP_PREFILL"] = value
            assert NemoChonkAdapter._prefill_reserve_bytes() < plain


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
    for test in (test_number_of_slots, test_switch, test_traces_do_not_change_the_memory_reserve, test_workspace_is_never_allocated_under_a_trace):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
