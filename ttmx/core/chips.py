# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Resets the boards when another engine's firmware ran on them last.

Bare-metal engines and TT-Metal leave their own firmware running on the cores and Ethernet links. The next start of the
same one copes with that, another one crashes or hangs (seen in both directions between Hy4.1-Flash and NemoChonk on TT-NN).
`~/.cache/ttmx/chips.json` holds what ttmx started last. After a boot, or without that file, it is unknown, which counts as
another engine. What other programs run on the chips is not seen.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

TT_METAL = "tt-metal"  # all TT-NN models: they share one firmware
PROC = Path("/proc/driver/tenstorrent")
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
CLAIMED = "TTMX_CHIPS_PREPARED"  # tells a ttmx that a bundle's run.sh starts that this is done
SETTLE_S = 20.0  # the Ethernet links come up after tt-smi has returned


def state_file() -> Path:
    return Path(os.environ.get("TTMX_CHIP_STATE", "~/.cache/ttmx/chips.json")).expanduser()


def present() -> List[str]:
    return sorted(p.name for p in PROC.iterdir() if p.name.isdigit()) if PROC.is_dir() else []


def users() -> List[str]:
    """PIDs that have a chip open."""
    return sorted({pid for chip in present() for pid in (PROC / chip / "pids").read_text().split()})


def last_engine() -> Optional[str]:
    try:
        state = json.loads(state_file().read_text(encoding="utf-8"))
        return state["engine"] if state["boot"] == BOOT_ID.read_text().strip() else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _remember(engine: Optional[str]) -> None:
    new = state_file().with_suffix(".new")
    new.write_text(json.dumps({"engine": engine, "boot": BOOT_ID.read_text().strip()}), encoding="utf-8")
    new.replace(state_file())


def find_tt_smi() -> Optional[str]:
    own = Path("~/.tenstorrent-venv/bin/tt-smi").expanduser()
    return os.environ.get("TT_SMI") or shutil.which("tt-smi") or (str(own) if own.is_file() else None)


def _say(text: str) -> None:
    print(f"ttmx: {text}", file=sys.stderr, flush=True)


def reset(sleep: Callable[[float], None] = time.sleep) -> None:
    """Reset all boards. RuntimeError if somebody uses them or the reset fails."""
    tt_smi = find_tt_smi()
    if tt_smi is None:
        raise RuntimeError("tt-smi not found: install it, or set TT_SMI to its path")
    if users():
        raise RuntimeError(f"the chips are in use by PID {', '.join(users())}: stop that first")
    state_file().parent.mkdir(parents=True, exist_ok=True)
    _remember(None)
    done = subprocess.run([tt_smi, "-r"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    if done.returncode:
        raise RuntimeError(f"{tt_smi} -r failed with exit code {done.returncode}: {done.stdout.strip()[-500:]}")
    sleep(SETTLE_S)


def prepare(engine: str, devices: int, *, may_reset: bool = True, sleep: Callable[[float], None] = time.sleep) -> None:
    """Call right before `engine` starts on `devices` chips. RuntimeError if it would start on another one's firmware."""
    chips = present()
    if not chips or os.environ.get(CLAIMED):
        return
    state_file().parent.mkdir(parents=True, exist_ok=True)
    with open(state_file().with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        last = last_engine()
        if devices < len(chips):
            engine = f"{engine} on {devices} of {len(chips)} chips"
        if last != engine:
            before = f"the chips last ran {last}" if last else "it is not known what ran on the chips last"
            advice = "If the start fails or hangs, stop everything on the chips and run `ttmx chips reset`."
            if not may_reset:
                _say(f"{before}; starting {engine} without a board reset, as asked. {advice}")
            elif devices < len(chips):
                _say(f"{before}. The others may be in use, so ttmx starts {engine} without a board reset. {advice}")
            elif find_tt_smi() is None:
                _say(f"{before}, and tt-smi was not found to reset them before {engine} starts. {advice}")
            else:
                _say(f"{before}. Switching to {engine} needs a board reset: about a minute ...")
                reset(sleep)
                _say("boards reset.")
        _remember(engine)
    os.environ[CLAIMED] = "1"
