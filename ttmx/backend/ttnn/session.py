# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Tenstorrent chip lock manager (lock: emx vs standalone) and DeviceSession re-export."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
from typing import List, Literal, Sequence

from ttmx.backend.ttnn.lifecycle import DeviceSession  # canonical implementation; no second copy

DEFAULT_LOCK_PATTERN = "/var/tmp/tenstorrent/chip-{n}.lock"


def check_chips_idle(chip_ids: Sequence[int]) -> List[str]:
    """Return non-empty list of busy chip descriptions from /proc/driver/tenstorrent/<n>/pids."""
    busy: List[str] = []
    for n in chip_ids:
        p = Path(f"/proc/driver/tenstorrent/{n}/pids")
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                busy.append(f"chip {n}: pids={txt}")
    return busy


class ChipLockManager:
    """Acquires per-chip flock(2) locks in standalone mode; no-op under `lock: emx`.

    Under `lock: emx`, endpointmaxxing already holds the flock(2) FDs and passes them
    as inherited ExtraFiles; taking locks again would deadlock or contend with emx.
    """

    def __init__(
        self,
        chip_ids: Sequence[int],
        lock_mode: Literal["self", "emx", "none"] = "self",
        lock_pattern: str = DEFAULT_LOCK_PATTERN,
    ) -> None:
        self.chip_ids = tuple(int(c) for c in chip_ids)
        self.lock_mode = lock_mode
        self.lock_pattern = lock_pattern
        self._fds: List[int] = []

    def acquire(self) -> None:
        if self.lock_mode != "self":
            return
        busy = check_chips_idle(self.chip_ids)
        if busy:
            raise RuntimeError("Tenstorrent chips busy: " + "; ".join(busy))
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        try:
            for n in self.chip_ids:
                lp = Path(self.lock_pattern.replace("{n}", str(n)))
                lp.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(str(lp), flags, 0o666)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    os.close(fd)
                    raise RuntimeError(f"chip {n} lock {lp} is held by another job") from exc
                self._fds.append(fd)
        except Exception:
            self.release()
            raise

    def release(self) -> None:
        for fd in self._fds:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __enter__(self) -> "ChipLockManager":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


__all__ = ["DeviceSession", "ChipLockManager", "check_chips_idle"]
