# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""EndpointMaxxing (emx) native engine integration for ttmx."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ttmx.core.bundles import BUILTIN_BUNDLES, BundleManifest, list_bundles, repo_id_to_dirname

EMX_ENGINE_MANIFEST = """# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
spec: emx.engine/v1
id: ttmx
name: TTMaxxing (ttmx) native Tenstorrent Blackhole engine ({devices}x chip)
description: >-
  Native TTMaxxing (ttmx) CLI serving bare-metal (ttx.bundle/v1, tt-regen/v1),
  TT-NN v6 (tt-model/v6), and RapidTT bundles directly on Blackhole hardware
  without Docker. Registered model path is the local bundle directory.
homepage: https://github.com/LottoLottoLotto/ttmaxxing

binary:
  env: TTMX_BIN
  candidates: [{candidates}]
  version: ["--version"]

launch:
  command:
    - "{bin}"
    - serve
    - "{model_path}"
    - --host
    - 127.0.0.1
    - --port
    - "{port}"
    - --served-model-name
    - "{name}"
  stop_signal: SIGTERM
  stop_timeout: 30s

health:
  path: /health
  timeout: 15m

accelerator:
  kind: tenstorrent
  devices: {devices}
  lock: emx
  reset_on_kill: true

flags:
  ctx: ["--max-ctx", "{value}"]

detect:
  tt-bundle:
    files: [tt-bundle.yaml, tt_kernel_manifest.json, bundle_config.json]
    config: [config.json, hf/config.json]

capabilities:
  formats: [tt-bundle]
  quantizations: ["*"]
  apis: [chat, completions]
  features: [tenstorrent, baremetal, diffusion, ttnn, tools]

routing:
  priority: {tt-bundle: 100}

memory:
  mode: none

slots:
  count: 1
"""


def detect_tt_devices() -> int:
    """Count Tenstorrent chips exposed by TT-KMD (defaults to 1 when none detected)."""
    proc_tt = Path("/proc/driver/tenstorrent")
    if proc_tt.is_dir():
        chips = [p for p in proc_tt.iterdir() if p.name.isdigit()]
        if chips:
            return len(chips)
    return 1


def render_emx_manifest(ttmx_bin: Optional[str] = None, *, devices: int = 0) -> str:
    """Return the emx.engine/v1 YAML manifest for ttmx."""
    candidates: List[str] = ["ttmx", '"{home}/.local/bin/ttmx"']
    if ttmx_bin and ttmx_bin not in ("ttmx",):
        candidates.append(ttmx_bin)
    eff_devices = devices if devices > 0 else detect_tt_devices()
    return (
        EMX_ENGINE_MANIFEST.replace("{candidates}", ", ".join(candidates))
        .replace("{devices}", str(eff_devices))
    )


def find_emx_binary(explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        return explicit if Path(explicit).exists() or shutil.which(explicit) else None
    found = shutil.which("emx")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "emx"
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    return None


def emx_model_name_for_bundle(bundle: BundleManifest) -> str:
    """Pick a clean emx model alias for an installed ttmx bundle."""
    dirname = bundle.bundle_dir.name
    for entry in BUILTIN_BUNDLES:
        if repo_id_to_dirname(entry.repo_id) == dirname:
            return entry.alias
    raw = (bundle.name or dirname).strip().lower()
    cleaned = re.sub(r"[^a-z0-9._:-]+", "-", raw).strip("-.")
    return cleaned or "ttmx-model"


def setup_emx_engine(
    *,
    emx_bin: Optional[str] = None,
    devices: int = 0,
    force: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Validate and register the native ttmx engine manifest in emx."""
    emx = find_emx_binary(emx_bin)
    if not emx:
        return {"status": "error", "error": "emx binary not found on PATH or ~/.local/bin/emx"}

    eff_devices = devices if devices > 0 else detect_tt_devices()
    yaml_text = render_emx_manifest(devices=eff_devices)
    if dry_run:
        return {
            "status": "ok",
            "dry_run": True,
            "emx_bin": emx,
            "devices": eff_devices,
            "manifest": yaml_text,
        }

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix="ttmx-emx-", delete=False, encoding="utf-8") as tf:
        tf.write(yaml_text)
        tmp_path = Path(tf.name)
    try:
        val = subprocess.run([emx, "engine", "validate", str(tmp_path)], capture_output=True, text=True)
        if val.returncode != 0:
            return {
                "status": "error",
                "step": "validate",
                "returncode": val.returncode,
                "stdout": val.stdout.strip(),
                "stderr": val.stderr.strip(),
            }
        add_cmd = [emx, "engine", "add", str(tmp_path), "--trust"]
        if force:
            add_cmd.append("--force")
        add = subprocess.run(add_cmd, capture_output=True, text=True)
        if add.returncode != 0:
            return {
                "status": "error",
                "step": "add",
                "returncode": add.returncode,
                "stdout": add.stdout.strip(),
                "stderr": add.stderr.strip(),
            }
        return {
            "status": "ok",
            "emx_bin": emx,
            "validate": val.stdout.strip(),
            "add": add.stdout.strip(),
        }
    finally:
        tmp_path.unlink(missing_ok=True)


def sync_bundles_to_emx(
    *,
    emx_bin: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    models: Optional[Sequence[str]] = None,
    force: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Register locally installed ttmx bundles with emx (using native tt-bundle auto-detection)."""
    emx = find_emx_binary(emx_bin)
    if not emx:
        return {"status": "error", "error": "emx binary not found on PATH or ~/.local/bin/emx"}

    wanted = {m.strip().lower() for m in (models or []) if m.strip()}
    bundles = list_bundles(cache_dir=cache_dir)
    results: List[Dict[str, Any]] = []
    errors = 0

    for b in bundles:
        alias = emx_model_name_for_bundle(b)
        if wanted and alias.lower() not in wanted and b.name.lower() not in wanted:
            continue
        cmd = [emx, "model", "add", alias, str(b.bundle_dir)]
        if b.max_model_len > 0:
            cmd.extend(["--ctx", str(b.max_model_len)])
        if force:
            cmd.append("--force")
        if dry_run:
            results.append({"name": alias, "bundle_dir": str(b.bundle_dir), "cmd": cmd, "status": "dry_run"})
            continue
        proc = subprocess.run(cmd, capture_output=True, text=True)
        ok = proc.returncode == 0
        if not ok:
            errors += 1
        results.append(
            {
                "name": alias,
                "bundle_dir": str(b.bundle_dir),
                "status": "ok" if ok else "error",
                "output": (proc.stdout or proc.stderr).strip(),
            }
        )

    return {
        "status": "ok" if errors == 0 else "error",
        "emx_bin": emx,
        "count": len(results),
        "errors": errors,
        "models": results,
    }
