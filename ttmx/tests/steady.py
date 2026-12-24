# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""For tests that must also pass on a busy machine: wait for what happens, not for how long it usually takes."""
from __future__ import annotations

import time
from typing import Callable

PATIENCE_S = 60.0  # only a test that fails takes that long


def until(happened: Callable[[], object], what: str = "it did not happen") -> None:
    end = time.monotonic() + PATIENCE_S
    while not happened():
        assert time.monotonic() < end, what
        time.sleep(0.002)
