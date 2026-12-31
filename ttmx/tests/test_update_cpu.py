# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Cardless CPU tests for `ttmx update`."""
from __future__ import annotations

import tempfile
from pathlib import Path

from ttmx.core.update import (
    build_rapidtt_update_cmd,
    build_ttmx_update_cmd,
    check_latest_github_version,
    detect_install_mode,
    run_update,
)


def test_update_helpers() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        assert detect_install_mode(root) == "pip"
        (root / ".git").mkdir()
        assert detect_install_mode(root) == "git"

        assert build_ttmx_update_cmd("git", root) == ["git", "-C", str(root), "pull", "--ff-only"]
        assert build_ttmx_update_cmd("git", root, target_ref="v0.3.2") == [
            "git", "-C", str(root), "fetch", "--tags", "origin",
        ]
        pip_cmd = build_ttmx_update_cmd("pip", root, target_ref="v0.3.2", python_exe="/usr/bin/python3")
        assert pip_cmd == [
            "/usr/bin/python3", "-m", "pip", "install", "--upgrade",
            "git+https://github.com/LottoLottoLotto/ttmaxxing.git@v0.3.2#egg=ttmx[bundles]",
        ]

        rbin = root / "rapidtt" / "bin" / "rapidtt"
        rbin.parent.mkdir(parents=True)
        rbin.write_text("", encoding="utf-8")
        assert build_rapidtt_update_cmd(rbin) == ["git", "-C", str((root / "rapidtt").resolve()), "pull", "--ff-only"]

        latest = check_latest_github_version(fetcher=lambda _url: {"tag_name": "v9.9.9"})
        assert latest == "v9.9.9"

        rep = run_update(check_only=True, pkg_root=root, fetcher=lambda _url: {"tag_name": "v9.9.9"})
        assert rep["status"] == "ok"
        assert rep["install_mode"] == "git"
        assert rep["latest_release"] == "v9.9.9"
        assert rep["update_available"] is True
        assert rep["updated"] is False


if __name__ == "__main__":
    test_update_helpers()
    print("UPDATE CPU TESTS PASSED")
