# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""For card checks that run operations of their own next to live traces.

A program that is compiled while traces are live puts its binaries where a trace may write, so tt-metal and our guards stop
the run. Everything a check does between two replays must therefore have run, with the same shapes, before the capture.
"""
from __future__ import annotations

import contextlib
from typing import Any, Callable, Iterator
from unittest.mock import patch

from ttmx.models.nemochonk.adapter import NemoChonkAdapter


@contextlib.contextmanager
def run_before_capture(check: Callable[[NemoChonkAdapter], Any]) -> Iterator[None]:
    """Create a server's adapter inside. `check` then runs with the graphs of its traces, until nothing compiles any more;
    what it leaves in the caches and states is cleared with what the graphs leave."""
    graphs = NemoChonkAdapter._run_all_graphs

    def both(adapter: NemoChonkAdapter) -> None:
        check(adapter)
        graphs(adapter)

    with patch.object(NemoChonkAdapter, "_run_all_graphs", both):
        yield


@contextlib.contextmanager
def no_new_programs(device: Any, what: str) -> Iterator[None]:
    """Name the part of a check that compiles, instead of leaving it to the next replay to find out."""
    before = device.num_program_cache_entries()
    yield
    grown = device.num_program_cache_entries() - before
    if grown:
        raise RuntimeError(f"{what} compiled {grown} programs next to live traces: it must run before the capture too")
