# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Custom Tensix kernel registry with preflight & staged-test metadata."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

KERNEL_ROOT = Path(__file__).resolve().parent / "src"


@dataclass(frozen=True)
class KernelMeta:
    name: str
    source_file: str
    max_dm_stack_bytes: int = 256
    static_vc_disabled: bool = True


KERNELS: Tuple[KernelMeta, ...] = (
    KernelMeta("k1_moe_experts", "nemochonk_experts_kernel.cpp"),
    KernelMeta("expert_batches", "nemochonk_expert_batches.cpp"),
    KernelMeta("k2_gdp_step", "nemochonk_gdp_step.cpp"),
    KernelMeta("wy_scan", "nemochonk_wy_scan.cpp"),
    KernelMeta("wy_tinv", "nemochonk_wy_tinv.cpp"),
    KernelMeta("gdp_conv_silu_split", "nemochonk_gdp_conv_silu_split.cpp"),
    KernelMeta("shard_minp", "nemochonk_shard_minp.cpp"),
    KernelMeta("logit_row", "nemochonk_logit_row.cpp"),
    KernelMeta("kv_row_append", "nemochonk_kv_row_append.cpp"),
    KernelMeta("kv_block_copy", "nemochonk_kv_block_copy.cpp"),
    KernelMeta("row_copy", "nemochonk_row_copy.cpp"),
)
