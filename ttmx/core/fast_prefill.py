# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Default server switches for the approved prefill and decode flags (`ttmx serve`)."""
from __future__ import annotations

import os
from typing import Dict, Optional

# The set that passed the accuracy and needle gates together. TTMX_MOE_DEVICE_TOPK was not part of those runs. How much
# memory prefill needs depends on these (`fast_prefill_enabled`).
FAST_PREFILL: Dict[str, str] = {
    "TTMX_FUSED_WIDE_PREFILL": "rows",
    "TTMX_FUSED_GDP_PREFILL": "1",
    "TTMX_EXPERT_BATCH": "4",
    "TTMX_EXPERT_ROWS": "1",
    "TTMX_FUSED_FFN_ACT": "1",
}

FAST_DECODE: Dict[str, str] = {
    "TTMX_BATCHED_MINP": "1",
    "TTMX_PACK_LANES": "1",
    "TTMX_FUSED_KV_APPEND": "1",
    "TTMX_ROW_POOL": "1",  # needs the one before
    "TTMX_COUPLED_DRAFTS": "1",
    "TTMX_BATCHED_MTP": "1",
}

# What `ttmx serve --fast-prefill` and `--fast-decode` switch. Prefill from traces, for one prompt or a group, runs the same
# ops, so it is not in FAST_PREFILL, which the card checks turn on to measure prefill itself.
SERVE_PREFILL: Dict[str, str] = {**FAST_PREFILL, "TTMX_TRACED_PREFILL": "1", "TTMX_GROUP_PREFILL": "1"}
SERVE_DECODE = FAST_DECODE


def set_server_flags(flags: Dict[str, str], on: Optional[bool]) -> None:
    """Turn all `flags` on or off. None: on, but for those that the environment sets."""
    for name, value in flags.items():
        if on is None:
            os.environ.setdefault(name, value)
        else:
            os.environ[name] = value if on else "0"


def enable_fast_prefill() -> None:
    """Turn on the approved prefill flags."""
    os.environ.update(FAST_PREFILL)


def fast_prefill_enabled() -> bool:
    return all(os.environ.get(name, "0").strip().lower() == value for name, value in FAST_PREFILL.items())
