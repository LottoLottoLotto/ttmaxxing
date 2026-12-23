# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Gate check of the trace-arena section in /health."""
from __future__ import annotations

from typing import Any, Dict, Mapping

CHIPS = 4


def assert_arena_guard_active(health: Mapping[str, Any]) -> Dict[str, Any]:
    """Return `health["trace_arena"]`; raise unless every persistent trace has recorded scratch on all chips.

    Without recorded ranges the arena guard compares live tensors with nothing and never fails.
    """
    arena = health.get("trace_arena") or {}
    traces = arena.get("active_traces") or []
    ranges, chips = arena.get("scratch_range_counts") or {}, arena.get("chips_checked") or {}
    bad = [t for t in traces if int(ranges.get(t, 0)) < 1 or int(chips.get(t, 0)) != CHIPS]
    if not traces or bad:
        raise AssertionError(f"trace arena guard is inactive: traces={traces}, without ranges on {CHIPS} chips={bad}")
    return arena
