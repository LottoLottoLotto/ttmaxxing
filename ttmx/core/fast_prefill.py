# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Default server switches for the approved prefill and decode flags (`ttmx serve`)."""
from __future__ import annotations

import os
from typing import Dict

# The set that passed the accuracy and needle gates together. TTMX_MOE_DEVICE_TOPK was not part of those runs.
FAST_PREFILL: Dict[str, str] = {
    "TTMX_FUSED_WIDE_PREFILL": "rows",
    "TTMX_FUSED_GDP_PREFILL": "1",
    "TTMX_EXPERT_BATCH": "4",
    "TTMX_EXPERT_ROWS": "1",
    "TTMX_FUSED_FFN_ACT": "1",
}
FAST_PREFILL_OFF: Dict[str, str] = {name: "0" for name in FAST_PREFILL}

# The four decode flags approved in integration-1 (9a098ec).
FAST_DECODE: Dict[str, str] = {
    "TTMX_BATCHED_MINP": "1",
    "TTMX_PACK_LANES": "1",
    "TTMX_FUSED_KV_APPEND": "1",
    "TTMX_COUPLED_DRAFTS": "1",
}
FAST_DECODE_OFF: Dict[str, str] = {name: "0" for name in FAST_DECODE}


def enable_fast_prefill(*, override: bool = True) -> None:
    """Turn on the approved prefill flags. With override=False, respect any explicit env var."""
    if override:
        os.environ.update(FAST_PREFILL)
    else:
        for name, value in FAST_PREFILL.items():
            os.environ.setdefault(name, value)


def disable_fast_prefill() -> None:
    """Turn off every flag of the approved prefill set."""
    os.environ.update(FAST_PREFILL_OFF)


def enable_fast_decode(*, override: bool = True) -> None:
    """Turn on the four approved decode flags. With override=False, respect any explicit env var."""
    if override:
        os.environ.update(FAST_DECODE)
    else:
        for name, value in FAST_DECODE.items():
            os.environ.setdefault(name, value)


def disable_fast_decode() -> None:
    """Turn off every flag of the approved decode set."""
    os.environ.update(FAST_DECODE_OFF)


def fast_prefill_enabled() -> bool:
    return all(os.environ.get(name, "0").strip().lower() == value for name, value in FAST_PREFILL.items())


def fast_decode_enabled() -> bool:
    return all(os.environ.get(name, "0").strip().lower() == value for name, value in FAST_DECODE.items())
