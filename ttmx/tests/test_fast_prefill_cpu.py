#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for `ttmx serve --fast-prefill`: one switch, every flag of the set on, each visible in /health."""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: F401  (installs the ttnn stub)

import ttmx.cli as cli
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.core.fast_prefill import FAST_PREFILL
from ttmx.models.nemochonk.adapter import NemoChonkAdapter
from ttmx.models.nemochonk.model import NemoChonkModelTT

SHOWN = {  # what /health must say for the flags of the set, and without them
    "sparse_prefill": (True, False), "fused_wide_prefill": ("rows", "off"), "fused_gdp_prefill": (True, False),
    "expert_batch": (4, 0), "expert_rows": (True, False), "fused_ffn_act": (True, False), "fast_prefill": (True, False),
}


def serve(*flags: str, **env: str) -> Dict[str, Any]:
    """Start the server up to the point where it would listen; returns what the real adapter reports there."""
    seen: List[Dict[str, Any]] = []

    def listen(*a, **k) -> int:
        seen.append(NemoChonkAdapter.loaded_runtime_info(MagicMock()))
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
