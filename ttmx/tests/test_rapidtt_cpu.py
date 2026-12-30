# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Cardless CPU tests for RapidTT integration in ttmx."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from ttmx.core.rapidtt import (
    RAPIDTT_MODELS,
    build_rapidtt_env,
    build_rapidtt_get_cmd,
    build_rapidtt_levels_cmd,
    build_rapidtt_serve_cmd,
    build_rapidtt_setup_cmd,
    check_rapidtt_iommu,
    find_rapidtt_bin,
    format_iommu_error,
    format_rapidtt_model_arg,
    has_rapidtt_runtime,
    has_rapidtt_weights,
    list_rapidtt_catalog,
    resolve_rapidtt_target,
)


def test_catalog_and_resolution() -> None:
    assert len(RAPIDTT_MODELS) == 5
    cat = list_rapidtt_catalog()
    assert len(cat) == 5
    names = {c["name"] for c in cat}
    assert {
        "rapidtt/qwen4-35b-a3b",
        "rapidtt/muse-glimmer-1.5",
        "rapidtt/deepseek-v4.1-flash-1214",
        "rapidtt/mistral-5-nano",
        "rapidtt/mistral-5-flash",
    } == names

    # Explicit rapidtt/ prefix and HF repo ID always resolve
    r1 = resolve_rapidtt_target("rapidtt/qwen4-35b-a3b")
    assert r1 is not None and r1[0].model_id == "qwen4-35b-a3b" and r1[1] == ""

    r2 = resolve_rapidtt_target("rapidtt/deepseek-v4.1-flash:compact")
    assert r2 is not None and r2[0].model_id == "deepseek-v4.1-flash-1214" and r2[1] == "compact"
    assert format_rapidtt_model_arg(*r2) == "deepseek-v4.1-flash-1214:compact"

    r3 = resolve_rapidtt_target("Drednauts/rapidtt-mistral-5-nano:standard")
    assert r3 is not None and r3[0].model_id == "mistral-5-nano" and r3[1] == "standard"

    # Bare model names do NOT hijack bundle resolution unless allow_bare=True
    assert resolve_rapidtt_target("qwen4-35b-a3b", allow_bare=False) is None
    r4 = resolve_rapidtt_target("qwen4-35b-a3b:high", allow_bare=True)
    assert r4 is not None and r4[0].model_id == "qwen4-35b-a3b" and r4[1] == "high"

    # Invalid precision level raises ValueError
    try:
        resolve_rapidtt_target("rapidtt/qwen4-35b-a3b:compact")
        raise AssertionError("Expected ValueError for unsupported level")
    except ValueError as exc:
        assert "compact" in str(exc)


def test_command_builders_and_env() -> None:
    fake_bin = Path("/opt/rapidtt/bin/rapidtt")
    assert build_rapidtt_setup_cmd(
        fake_bin,
        home=Path("/data/rapidtt"),
        hosts="localhost,user@host2",
        machine=Path("/tmp/machine.json"),
    ) == [
        "/opt/rapidtt/bin/rapidtt",
        "setup",
        "--home",
        "/data/rapidtt",
        "--machine",
        "/tmp/machine.json",
        "--hosts",
        "localhost,user@host2",
    ]

    assert build_rapidtt_levels_cmd(fake_bin, "qwen4-35b-a3b", cards=2) == [
        "/opt/rapidtt/bin/rapidtt",
        "levels",
        "qwen4-35b-a3b",
        "--cards",
        "2",
    ]

    assert build_rapidtt_get_cmd(
        fake_bin,
        "deepseek-v4.1-flash-1214:compact",
        cards=4,
        host_rank=1,
        jobs=12,
        list_only=True,
        home=Path("/data/rapidtt"),
    ) == [
        "/opt/rapidtt/bin/rapidtt",
        "get",
        "deepseek-v4.1-flash-1214:compact",
        "--home",
        "/data/rapidtt",
        "--cards",
        "4",
        "--host",
        "1",
        "--jobs",
        "12",
        "--list",
    ]

    assert build_rapidtt_serve_cmd(
        fake_bin,
        "mistral-5-nano:standard",
        host="0.0.0.0",
        port=18099,
        cards=2,
        hosts="localhost,user@host2",
        batch=16,
        kv_pool="256k",
        max_model_len=262144,
        no_images=True,
    ) == [
        "/opt/rapidtt/bin/rapidtt",
        "serve",
        "mistral-5-nano:standard",
        "--host",
        "0.0.0.0",
        "--port",
        "18099",
        "--hosts",
        "localhost,user@host2",
        "--cards",
        "2",
        "--batch",
        "16",
        "--kv-pool",
        "256k",
        "--max-model-len",
        "262144",
        "--no-images",
    ]

    env = build_rapidtt_env({"TTMX_API_KEY": "sk-test"}, home=Path("/data/rapidtt"))
    assert env["RAPIDTT_API_KEY"] == "sk-test"
    assert env["RAPIDTT_HOME"] == "/data/rapidtt"

    # Existing RAPIDTT_API_KEY takes precedence over TTMX_API_KEY
    env2 = build_rapidtt_env({"TTMX_API_KEY": "sk-a", "RAPIDTT_API_KEY": "sk-b"})
    assert env2["RAPIDTT_API_KEY"] == "sk-b"


def test_find_bin_and_cli() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        b = root / "bin" / "rapidtt"
        b.parent.mkdir(parents=True)
        b.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        assert find_rapidtt_bin(root) == b.resolve()

        # Runtime & weights detection
        rhome = root / "home"
        assert has_rapidtt_runtime(rhome) is False
        assert has_rapidtt_weights("muse-glimmer-1.5", rhome) is False
        (rhome / "runtime").mkdir(parents=True)
        (rhome / "runtime" / "python").write_text("", encoding="utf-8")
        (rhome / "muse-glimmer-1.5" / "standard").mkdir(parents=True)
        assert has_rapidtt_runtime(rhome) is True
        assert has_rapidtt_weights("muse-glimmer-1.5", rhome) is True
        cat = list_rapidtt_catalog(rapidtt_dir=root, home=rhome)
        gl = [x for x in cat if x["model_id"] == "muse-glimmer-1.5"][0]
        assert gl["engine_installed"] is True and gl["weights_installed"] is True

        # IOMMU preflight check (DMA-FQ passes, identity fails)
        sysfs = root / "sysfs"
        (sysfs / "tenstorrent!0" / "device" / "iommu_group").mkdir(parents=True)
        (sysfs / "tenstorrent!0" / "device" / "iommu_group" / "type").write_text("DMA-FQ\n", encoding="utf-8")
        assert check_rapidtt_iommu(sysfs) == []
        (sysfs / "tenstorrent!0" / "device" / "iommu_group" / "type").write_text("identity\n", encoding="utf-8")
        bad = check_rapidtt_iommu(sysfs)
        assert bad == [("0", "identity")]
        assert "iommu=pt" in format_iommu_error(bad)

    # Smoke-test CLI `rapidtt list` and `list-models`
    repo_root = Path(__file__).resolve().parents[2]
    out1 = subprocess.check_output(
        [sys.executable, "-m", "ttmx.cli", "rapidtt", "list"],
        cwd=str(repo_root),
        text=True,
    )
    items = json.loads(out1)
    assert len(items) == 5 and any(x["model_id"] == "qwen4-35b-a3b" for x in items)

    out2 = subprocess.check_output(
        [sys.executable, "-m", "ttmx.cli", "list-models"],
        cwd=str(repo_root),
        text=True,
    )
    models = json.loads(out2)
    assert "rapidtt_models" in models and len(models["rapidtt_models"]) == 5


if __name__ == "__main__":
    test_catalog_and_resolution()
    test_command_builders_and_env()
    test_find_bin_and_cli()
    print("RAPIDTT CPU TESTS PASSED")
