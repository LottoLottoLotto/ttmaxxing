# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Bare-metal 1x Blackhole P150 Qwen4-35B-A3B model plugin (`libqwen4_regen.so`)."""

from .adapter import Qwen4BaremetalAdapter
from .tokenizer import Qwen4BaremetalTokenizer

__all__ = ["Qwen4BaremetalAdapter", "Qwen4BaremetalTokenizer"]
