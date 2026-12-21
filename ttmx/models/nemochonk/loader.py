# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer and checkpoint loader entry point for NemoChonk."""
from __future__ import annotations

from pathlib import Path
from typing import Union

from ttmx.models.nemochonk.tekken_fast import FastTekkenV15


class NemoChonkTokenizer(FastTekkenV15):
    """Loads FastTekkenV15 from a NemoChonk model directory or tekken.json path."""

    def __init__(self, model_dir_or_tekken: Union[Path, str]) -> None:
        p = Path(model_dir_or_tekken)
        tekken_path = p / "tekken.json" if p.is_dir() else p
        super().__init__(tekken_path)


__all__ = ["NemoChonkTokenizer"]
