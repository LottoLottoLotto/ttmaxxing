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
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

TT_METAL = "tt-metal"  # all TT-NN models: they share one firmware
PROC = Path("/proc/driver/tenstorrent")
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
CLAIMED = "TTMX_CHIPS_PREPARED"  # tells a ttmx that a bundle's run.sh starts that this is done
SETTLE_S = 20.0  # the Ethernet links come up after tt-smi has returned
GRACE_S = 10  # a server that was just stopped may still be closing the chips
STOP_S = 90


def state_file() -> Path:
    return Path(os.environ.get("TTMX_CHIP_STATE", "~/.cache/ttmx/chips.json")).expanduser()


def present() -> List[str]:
    return sorted(p.name for p in PROC.iterdir() if p.name.isdigit()) if PROC.is_dir() else []


def users() -> List[str]:
    """PIDs that have a chip open."""
    return sorted({pid for chip in present() for pid in (PROC / chip / "pids").read_text().split()})


def _state() -> Dict[str, Any]:
    try:
        state = json.loads(state_file().read_text(encoding="utf-8"))
        return state if state["boot"] == BOOT_ID.read_text().strip() else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def last_engine() -> Optional[str]:
    return _state().get("engine")


def last_model() -> Optional[str]:
    return _state().get("model") or last_engine()


def _remember(engine: Optional[str], model: Optional[str] = None, server: Optional[List[int]] = None) -> None:
    new = state_file().with_suffix(".new")
    new.write_text(json.dumps({"engine": engine, "model": model, "server": server, "boot": BOOT_ID.read_text().strip()}), encoding="utf-8")
    new.replace(state_file())


def _stat(pid: int) -> Optional[List[str]]:
    """/proc/PID/stat from the state field on, None if the process is gone."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return None
    return None if fields[0] == "Z" else fields


def _started(pid: int) -> Optional[int]:
    fields = _stat(pid)
    return int(fields[19]) if fields else None


def server_pid() -> Optional[int]:
    """The `ttmx serve` that started last, if it still runs."""
    pid, started = _state().get("server") or (0, 0)
    return pid if pid and _started(pid) == started else None


def _belongs_to(pid: int, ancestor: int) -> bool:
    while pid > 1:
        if pid == ancestor:
            return True
        fields = _stat(pid)
        pid = int(fields[1]) if fields else 0
    return False


def stop_server(sleep: Callable[[float], None] = time.sleep) -> bool:
    """Stop the running `ttmx serve` cleanly. False if there is none."""
    server = server_pid()
    if server is None:
        return False
    # a bundle's engine is a child, and a shell between the two would not pass the signal on
    engines = [int(pid) for pid in users() if _belongs_to(int(pid), server)]
    _say(f"stopping {last_model()} (PID {server}) ...")
    for pid in engines or [server]:
        os.kill(pid, signal.SIGTERM)
    for _ in range(STOP_S):
        if server_pid() is None and not set(map(str, engines)) & set(users()):
            return True
        sleep(1)
    raise RuntimeError(f"{last_model()} (PID {server}) did not stop within {STOP_S} s. Kill it, then run `ttmx chips reset`.")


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


def _wait_until_free(sleep: Callable[[float], None]) -> None:
    for _ in range(GRACE_S):
        if not users():
            return
        sleep(1)
    busy = users()
    if busy:
        server = server_pid()
        if server is not None and all(_belongs_to(int(pid), server) for pid in busy):
            raise RuntimeError(f"{last_model()} is running (PID {server}). Use `ttmx switch` instead of `ttmx serve` to replace it, or `ttmx stop` first.")
        raise RuntimeError(f"the chips are in use by PID {', '.join(busy)}, which `ttmx serve` did not start: stop that first (`emx stop` if emx runs it)")


def prepare(
    engine: str,
    devices: int,
    *,
    model: Optional[str] = None,
    server: bool = False,
    replace: bool = False,
    may_reset: bool = True,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Call right before `engine` starts on `devices` chips. RuntimeError if it would start on another one's firmware.

    `model` is its name for messages. `server`: this process stays its parent, so `stop_server` may stop it later.
    `replace`: stop the running server first.
    """
    chips = present()
    if not chips or os.environ.get(CLAIMED):
        return
    state_file().parent.mkdir(parents=True, exist_ok=True)
    with open(state_file().with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if replace:
            stop_server(sleep)
        if devices >= len(chips):
            _wait_until_free(sleep)
        last = last_engine()
        name = model or engine
        if devices < len(chips):
            engine = f"{engine} on {devices} of {len(chips)} chips"
        if last != engine:
            before = f"the chips last ran {last_model()}" if last else "it is not known what ran on the chips last"
            advice = "If the start fails or hangs, stop everything on the chips and run `ttmx chips reset`."
            if not may_reset:
                _say(f"{before}; starting {name} without a board reset, as asked. {advice}")
            elif devices < len(chips):
                _say(f"{before}. The others may be in use, so ttmx starts {name} on {devices} of {len(chips)} chips without a board reset. {advice}")
            elif find_tt_smi() is None:
                _say(f"{before}, and tt-smi was not found to reset them before {name} starts. {advice}")
            else:
                _say(f"{before}. Switching to {name} needs a board reset: about a minute ...")
                reset(sleep)
                _say("boards reset.")
        me = os.getpid()
        _remember(engine, name, [me, _started(me)] if server else None)
    os.environ[CLAIMED] = "1"
