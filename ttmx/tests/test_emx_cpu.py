# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Cardless CPU unit tests for ttmx.core.emx."""
from __future__ import annotations

import tempfile
from pathlib import Path

from ttmx.core.bundles import BundleManifest
from ttmx.core.emx import (
    emx_model_name_for_bundle,
    render_emx_manifest,
    setup_emx_engine,
    sync_bundles_to_emx,
)


def test_render_manifest_contains_native_tt_bundle_detect() -> None:
    y = render_emx_manifest("/usr/local/bin/ttmx", devices=4)
    assert "spec: emx.engine/v1" in y
    assert "id: ttmx" in y
    assert "devices: 4" in y
    assert '"{home}/.local/bin/ttmx"' in y
    assert "formats: [tt-bundle]" in y
    assert "tt-bundle.yaml" in y
    assert "tt_kernel_manifest.json" in y
    assert "hf/config.json" in y
    assert "priority: {tt-bundle: 100}" in y
    assert "/usr/local/bin/ttmx" in y


def test_emx_model_name_for_bundle_maps_catalog_aliases() -> None:
    b_dg = BundleManifest(
        spec="ttx.bundle/v1",
        name="diffusiongemma-26b-a4b-tt-baremetal-p150",
        bundle_dir=Path("/tmp/Lottolabs--DiffusionGemma-26B-A4B-TT-Baremetal-P150"),
    )
    assert emx_model_name_for_bundle(b_dg) == "diffusiongemma-26b"

    b_custom = BundleManifest(
        spec="ttx.bundle/v1",
        name="My Custom Model!",
        bundle_dir=Path("/tmp/Someone--Custom"),
    )
    assert emx_model_name_for_bundle(b_custom) == "my-custom-model"


def test_dry_run_setup_and_sync() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fake_emx = root / "emx"
        fake_emx.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_emx.chmod(0o755)

        rep = setup_emx_engine(emx_bin=str(fake_emx), dry_run=True)
        assert rep["status"] == "ok" and rep["dry_run"] is True
        assert "formats: [tt-bundle]" in rep["manifest"]

        bdir = root / "Lottolabs--DiffusionGemma-26B-A4B-TT-Baremetal-P150"
        bdir.mkdir()
        (bdir / "tt-bundle.yaml").write_text(
            "spec: ttx.bundle/v1\nname: diffusiongemma-26b\nmax_model_len: 262144\n",
            encoding="utf-8",
        )
        srep = sync_bundles_to_emx(emx_bin=str(fake_emx), cache_dir=root, dry_run=True)
        assert srep["status"] == "ok" and srep["count"] == 1
        cmd = srep["models"][0]["cmd"]
        assert cmd[:4] == [str(fake_emx), "model", "add", "diffusiongemma-26b"]
        assert "--engine" not in cmd
        assert "--ctx" in cmd and "262144" in cmd


if __name__ == "__main__":
    test_render_manifest_contains_native_tt_bundle_detect()
    test_emx_model_name_for_bundle_maps_catalog_aliases()
    test_dry_run_setup_and_sync()
    print("EMX CPU TESTS OK")
