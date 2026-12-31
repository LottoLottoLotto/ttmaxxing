# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Self-update helpers for `ttmx update` (git checkout, pip install, HF catalog, and RapidTT)."""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ttmx import __version__
from ttmx.core.bundles import sync_hf_catalog
from ttmx.core.rapidtt import find_rapidtt_bin

TTMX_GITHUB_REPO = "LottoLottoLotto/ttmaxxing"
TTMX_GIT_URL = f"https://github.com/{TTMX_GITHUB_REPO}.git"


def detect_install_mode(pkg_root: Optional[Path] = None) -> str:
    """Return 'git' for editable source checkouts, or 'pip' for installed wheel/site-packages."""
    root = (pkg_root or Path(__file__).resolve().parents[2]).resolve()
    if (root / ".git").exists():
        return "git"
    return "pip"


def check_latest_github_version(
    repo: str = TTMX_GITHUB_REPO,
    *,
    timeout: float = 10.0,
    fetcher: Optional[Callable[[str], Any]] = None,
) -> Optional[str]:
    """Fetch the latest release tag from GitHub (returns None on network/API error)."""
    url = f"https://api.github.com/repos/{repo}/releases/latest"
    try:
        if fetcher is not None:
            data = fetcher(url)
        else:
            req = urllib.request.Request(url, headers={"User-Agent": f"ttmx/{__version__}"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict):
            tag = str(data.get("tag_name") or "").strip()
            return tag or None
    except Exception:
        return None
    return None


def build_ttmx_update_cmd(
    mode: str,
    repo_root: Path,
    *,
    target_ref: str = "",
    python_exe: Optional[str] = None,
) -> List[str]:
    """Build the command to update ttmx itself."""
    if mode == "git":
        if target_ref:
            return ["git", "-C", str(repo_root), "fetch", "--tags", "origin"]
        return ["git", "-C", str(repo_root), "pull", "--ff-only"]
    py = python_exe or sys.executable
    ref_suffix = f"@{target_ref}" if target_ref else ""
    return [py, "-m", "pip", "install", "--upgrade", f"git+{TTMX_GIT_URL}{ref_suffix}#egg=ttmx[bundles]"]


def build_rapidtt_update_cmd(rapidtt_bin: Path) -> List[str]:
    """Build `git pull --ff-only` for a locally cloned RapidTT repo."""
    repo_root = rapidtt_bin.resolve().parents[1]
    return ["git", "-C", str(repo_root), "pull", "--ff-only"]


def run_update(
    *,
    check_only: bool = False,
    update_catalog: bool = False,
    include_community: bool = False,
    update_rapidtt: bool = False,
    target_ref: str = "",
    pkg_root: Optional[Path] = None,
    rapidtt_dir: Optional[Path] = None,
    fetcher: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Check or apply updates for ttmx, and optionally refresh the HF catalog and RapidTT."""
    root = (pkg_root or Path(__file__).resolve().parents[2]).resolve()
    mode = detect_install_mode(root)
    latest = check_latest_github_version(fetcher=fetcher)
    current = f"v{__version__}"
    report: Dict[str, Any] = {
        "current_version": current,
        "latest_release": latest,
        "install_mode": mode,
        "repo_root": str(root),
        "updated": False,
        "status": "ok",
    }

    if check_only:
        report["update_available"] = bool(latest and latest != current)
        return report

    cmd = build_ttmx_update_cmd(mode, root, target_ref=target_ref)
    report["ttmx_command"] = cmd
    rc = subprocess.call(cmd)
    if rc == 0 and mode == "git" and target_ref:
        rc = subprocess.call(["git", "-C", str(root), "checkout", target_ref])
    if rc != 0:
        report["status"] = f"ttmx_update_failed (rc={rc})"
        return report
    report["updated"] = True

    if update_catalog:
        cat_rep = sync_hf_catalog(include_community=include_community)
        report["catalog"] = {
            "total": cat_rep["total"],
            "new_count": cat_rep["new_count"],
            "path": cat_rep["path"],
            "errors": cat_rep["errors"],
        }

    if update_rapidtt:
        rbin = find_rapidtt_bin(rapidtt_dir)
        if rbin is None:
            report["rapidtt"] = {"status": "not_installed"}
        else:
            rcmd = build_rapidtt_update_cmd(rbin)
            rrc = subprocess.call(rcmd)
            report["rapidtt"] = {"command": rcmd, "rc": rrc, "status": "ok" if rrc == 0 else "failed"}

    return report
