# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Hybrid execution tiers (M4): CPU routed experts and NVMe/host lookup tables."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class CpuExpertTier(ABC):
    """Host-CPU cold routed expert compute tier (M4: MXFP4 / IQ3_S AVX-512/AVX2 pool)."""

    @abstractmethod
    def forward_layer(self, layer_idx: int, hidden: Any, expert_ids: Any, weights: Any) -> Any:
        ...


class EngramTier(ABC):
    """NVMe/host n-gram embedding lookup tier (M4: DeepSeek Engram / Qwen PLE)."""

    @abstractmethod
    def lookup(self, layer_idx: int, token_ids: Any) -> Any:
        ...
