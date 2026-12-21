# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Shared reusable Tenstorrent layer library (ops, gdp, dsa, moe, mtp, spec_sample).

Modules are lazily imported on attribute access so CPU-only callers do not trigger ttnn imports.
"""
from __future__ import annotations

import importlib
from typing import Any

_MODULES = {
    "ops": "ttmx.blocks.ops",
    "gdp": "ttmx.blocks.gdp",
    "gdp_wy_prefill": "ttmx.blocks.gdp_wy_prefill",
    "dsa": "ttmx.blocks.dsa",
    "moe": "ttmx.blocks.moe",
    "mtp": "ttmx.blocks.mtp",
    "spec_sample": "ttmx.blocks.spec_sample",
    "sampling": "ttmx.blocks.spec_sample",
}


def __getattr__(name: str) -> Any:
    if name in _MODULES:
        return importlib.import_module(_MODULES[name])
    raise AttributeError(f"module 'ttmx.blocks' has no attribute {name!r}")


__all__ = list(_MODULES.keys())
