# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Shared reusable Tenstorrent layer library (reused across NemoChonk, Qwen3.8, DeepSeek).

Modules are lazily imported on attribute access so CPU-only callers do not trigger ttnn imports.
"""
from __future__ import annotations

import importlib
from typing import Any

_BLOCK_MAP = {
    "gdp": "nemochonk_tt.gdp",
    "k2_gdp": "nemochonk_tt.k2_gdp",
    "gdp_wy_prefill": "nemochonk_tt.gdp_wy_prefill",
    "gdp_conv_split": "nemochonk_tt.gdp_conv_split",
    "dsa": "nemochonk_tt.dsa",
    "dsa_topk_mask": "nemochonk_tt.dsa_topk_mask",
    "moe": "nemochonk_tt.moe",
    "k1_moe": "nemochonk_tt.k1_moe",
    "grouped_experts": "nemochonk_tt.grouped_experts",
    "wide_norm": "nemochonk_tt.d2_wide",
    "d3_ops": "nemochonk_tt.d3_ops",
    "mtp": "nemochonk_tt.mtp",
    "sampling": "nemochonk_tt.spec_sample",
}


def __getattr__(name: str) -> Any:
    if name in _BLOCK_MAP:
        return importlib.import_module(_BLOCK_MAP[name])
    raise AttributeError(f"module 'ttmx.blocks' has no attribute {name!r}")


__all__ = list(_BLOCK_MAP.keys())
