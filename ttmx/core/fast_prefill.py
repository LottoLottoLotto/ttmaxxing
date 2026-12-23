# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""The one switch for the approved prefill flags (`ttmx serve --fast-prefill`)."""
from __future__ import annotations

import os
from typing import Dict

# The set that passed the accuracy and needle gates together. TTMX_MOE_DEVICE_TOPK was not part of those runs.
FAST_PREFILL: Dict[str, str] = {
    "TTMX_SPARSE_PREFILL": "1",
    "TTMX_FUSED_WIDE_PREFILL": "rows",
    "TTMX_FUSED_GDP_PREFILL": "1",
    "TTMX_EXPERT_BATCH": "4",
    "TTMX_EXPERT_ROWS": "1",
    "TTMX_FUSED_FFN_ACT": "1",
}


def enable_fast_prefill() -> None:
    """Set every flag of the set, also over other values. Call before the adapter is built or its process started."""
    os.environ.update(FAST_PREFILL)


def fast_prefill_enabled() -> bool:
    return all(os.environ.get(name, "0").strip().lower() == value for name, value in FAST_PREFILL.items())
