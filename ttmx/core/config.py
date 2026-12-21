# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Single-manifest runtime configuration for TTMaxxing (ttmx)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional


@dataclass(frozen=True)
class RuntimeConfig:
    model_name: str
    model_dir: Path
    cache_dir: Path
    k1_cache_dir: Path
    host: str = "127.0.0.1"
    port: int = 8010
    max_seq_len: int = 32768
    max_num_seqs: int = 1
    tp: int = 4
    lock_mode: Literal["self", "emx", "none"] = "self"
    backend: Literal["ttnn", "fake"] = "ttnn"
    api_key: str = ""
    warmup: bool = True
    served_model_name: Optional[str] = None
