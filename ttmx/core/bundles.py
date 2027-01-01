# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""ttx.bundle/v1 bundle management for ttmx (pull, list, resolve, remove)."""
from __future__ import annotations

import json
import mmap
import os
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ttmx.core.chips import TT_METAL


@dataclass(frozen=True)
class CatalogEntry:
    alias: str
    repo_id: str
    base_model: str
    hardware: str
    quantization: str
    max_ctx: int
    kind: str = "baremetal"
    mode: str = "autoregressive"
    aliases: Tuple[str, ...] = ()
    weights_repo_id: str = ""
    group: str = "baremetal-regen"
    notes: str = ""

    def to_dict(self, installed: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.alias,
            "aliases": list(self.aliases),
            "repo_id": self.repo_id,
            "base_model": self.base_model,
            "hardware": self.hardware,
            "quantization": self.quantization,
            "max_ctx": self.max_ctx,
            "kind": self.kind,
            "mode": self.mode,
            "group": self.group,
            "installed": installed,
        }
        if self.weights_repo_id:
            out["weights_repo_id"] = self.weights_repo_id
        if self.notes:
            out["notes"] = self.notes
        return out


BUILTIN_BUNDLES: Tuple[CatalogEntry, ...] = (
    # =========================================================================
    # Group 1: Bare-Metal -regen / tt-lab Bundles & Paired .ttq Weights
    # =========================================================================
    # --- 1x Blackhole P150a ---
    CatalogEntry(
        alias="diffusiongemma-26b",
        aliases=("diffusiongemma", "diffusion-26b", "diffusiongemma-26b-a4b-it", "google/diffusiongemma-26B-A4B-it"),
        repo_id="Lottolabs/DiffusionGemma-26B-A4B-TT-Baremetal-P150",
        base_model="google/diffusiongemma-26B-A4B-it",
        hardware="1x Blackhole P150a",
        quantization="Mixed BFP4/BFP8",
        max_ctx=262144,
        kind="baremetal",
        mode="diffusion",
        group="baremetal-regen",
    ),
    CatalogEntry(
        alias="qwen4-35b-p150",
        aliases=("qwen4-35b-a3b-p150", "qwen4-35b-a3b-p150-regen"),
        repo_id="tt-hous/qwen4-35b-a3b-p150-regen",
        weights_repo_id="tt-hous/Qwen4-35B-A3B-p150-ttq",
        base_model="Qwen/Qwen4-35B-A3B",
        hardware="1x Blackhole P150a",
        quantization="Mixed BFP4/BFP8 (ttq)",
        max_ctx=262144,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
        notes="tt-lab C++20, 34.1 GB weights + 11.5 GB mmap PLE table, up to 262K ctx (1u) or 4x32K",
    ),
    CatalogEntry(
        alias="dory2-4b-p150",
        aliases=("dory2.0-4b-p150", "dory2.0-4b-p150-regen", "dory2-4b"),
        repo_id="moconnor/dory2.0-4b-p150-regen",
        weights_repo_id="moconnor/Dory2.0-4B-P150-ttq",
        base_model="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B",
        hardware="1x Blackhole P150a",
        quantization="Mixed BFP4/BFP8 (ttq)",
        max_ctx=262144,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
    ),
    # --- 4x Blackhole QuietBox 2 (2x P300c) ---
    CatalogEntry(
        alias="qwen4-35b-qb2",
        aliases=("qwen4-35b-a3b-qb2", "qwen4-35b-a3b-qb2-regen"),
        repo_id="moconnor/qwen4-35b-a3b-qb2-regen",
        weights_repo_id="moconnor/Qwen4-35B-A3B-QB2-ttq",
        base_model="Qwen/Qwen4-35B-A3B",
        hardware="4x Blackhole QB2 (2x P300c)",
        quantization="Mixed BFP4/BFP8 (ttq)",
        max_ctx=1048576,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
        notes="tt-lab C++20, Adaptive MTP-3/1, opt-in DFlash2+SAM, 480c Vision, up to 1M CoW KV",
    ),
    CatalogEntry(
        alias="gemma4-31b-qb2",
        aliases=("gemma4-31b-qb2-regen", "gemma-4-31b-qb2"),
        repo_id="moconnor/gemma4-31b-qb2-regen",
        weights_repo_id="moconnor/Gemma-4-31B-IT-QB2-ttq",
        base_model="google/gemma-4-31B-it",
        hardware="4x Blackhole QB2 (2x P300c)",
        quantization="Mixed BFP4/BFP8 (ttq + MTP)",
        max_ctx=131072,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
        notes="gemma4-tt v2 bare-metal, 4-layer MTP Assistant (Top-64 Leviathan), 480c SigLIP Vision, 950/1350 MHz DVFS",
    ),
    CatalogEntry(
        alias="qwen3.8-flash-next-qb2",
        aliases=("qwen3.8-flash-next-qb2-regen", "qwen3.8-flash-next"),
        repo_id="apbernalTT/qwen3.8-flash-next-qb2-regen",
        weights_repo_id="apbernalTT/Qwen3.8-Flash-Next-QB2-ttq",
        base_model="Qwen/Qwen3.8-Flash-Next",
        hardware="4x Blackhole QB2 (2x P300c)",
        quantization="Mixed BFP4/BFP8 (ttq + MTP)",
        max_ctx=262144,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
        notes="Multimodal MoE (tt-lab), ~98 GiB mixed BFP4/BFP8 + 26.8 GiB mmap PLE, MTP-3/4, 256K ctx",
    ),
    CatalogEntry(
        alias="qwen3.8-27b-qb2",
        aliases=("qwen3.8-27b-qb2-regen",),
        repo_id="moconnor/qwen3.8-27b-qb2-regen",
        weights_repo_id="moconnor/Qwen3.8-27B-QB2-ttq",
        base_model="Qwen/Qwen3.8-27B",
        hardware="4x Blackhole QB2 (2x P300c)",
        quantization="Mixed BFP4/BFP8 (ttq + dflash2)",
        max_ctx=262144,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
        notes="qwen-tt, text/image/video, tool calling, DFlash2 speculative decoding, 262K ctx",
    ),
    CatalogEntry(
        alias="glimmer-1.5-30b-qb2",
        aliases=("muse-glimmer-1.5-30b-qb2-regen", "glimmer-1.5-30b-regen"),
        repo_id="moconnor/muse-glimmer-1.5-30b-qb2-regen",
        weights_repo_id="moconnor/Muse-Glimmer-1.5-30B-QB2-ttq",
        base_model="meta-llama/Muse-Glimmer-1.5-30B",
        hardware="4x Blackhole QB2 (2x P300c)",
        quantization="Mixed BFP4/BFP8 (ttq + dflash2)",
        max_ctx=131072,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
        notes="Pre-packed hardware-native Blackhole BFP .ttq weights (TP=4)",
    ),
    CatalogEntry(
        alias="inkling2-mini-qb2",
        aliases=("inkling2-mini-qb2-regen", "inkling-2-mini-qb2", "inkling-2-mini-qb2-regen", "moconnor/inkling-2-mini-qb2-regen"),
        repo_id="moconnor/inkling2-mini-qb2-regen",
        weights_repo_id="moconnor/Inkling-2-Mini-QB2-ttq",
        base_model="thinkingmachines/Inkling-2-Mini",
        hardware="4x Blackhole QB2 (2x P300c)",
        quantization="Mixed BFP4/BFP8 (ttq + MTP)",
        max_ctx=131072,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
        notes="21.7 GiB Core38 mixed BFP4/BFP8 24-layer looped MoE + spec decode",
    ),
    CatalogEntry(
        alias="nemochonk-95b-qb2",
        aliases=("nemochonk-nano-95b-a7b-preview-qb2-regen",),
        repo_id="moconnor/nemochonk-nano-95b-a7b-preview-qb2-regen",
        base_model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        hardware="4x Blackhole QB2 (2x P300c)",
        quantization="Mixed BFP4/BFP8 (regen)",
        max_ctx=262144,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
    ),
    CatalogEntry(
        alias="gpt-oss-120b-qb2",
        aliases=("gpt-oss-120b-qb2-regen",),
        repo_id="moconnor/gpt-oss-120b-qb2-regen",
        base_model="openai/gpt-oss-120b",
        hardware="4x Blackhole QB2 (2x P300c)",
        quantization="MoE + dflash (regen)",
        max_ctx=131072,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
    ),
    CatalogEntry(
        alias="glimmer-1.5-30b",
        aliases=("muse-glimmer-1.5-30b",),
        repo_id="Lottolabs/Muse-Glimmer-1.5-30B-TT-QB2-Experimental",
        base_model="meta-llama/Muse-Glimmer-1.5-30B",
        hardware="4x Blackhole QB2 (2x P300c)",
        quantization="Mixed BFP4/BFP8",
        max_ctx=32768,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
    ),
    CatalogEntry(
        alias="deepseek-v4.1-flash",
        aliases=("deepseek-v4.1",),
        repo_id="Lottolabs/DeepSeek-V4.1-Flash-TT-Baremetal-QB2-Experimental",
        base_model="deepseek-ai/DeepSeek-V4.1",
        hardware="4x Blackhole QB2 (2x P300c)",
        quantization="MXFP4/BFP8",
        max_ctx=131072,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
    ),
    CatalogEntry(
        alias="hy4.1-flash",
        aliases=("hy4.1", "tencent/Hy4.1-flash"),
        repo_id="Lottolabs/Hy4.1-Flash-TT-Baremetal-QB2-Experimental",
        base_model="tencent/Hy4.1-flash",
        hardware="4x Blackhole QB2 (2x P300c)",
        quantization="K-BFP4/BFP8 + DFly2.1",
        max_ctx=1048576,
        kind="baremetal",
        mode="autoregressive",
        group="baremetal-regen",
        notes="Weights are not included: download tencent/Hy4.1-flash and pack it with the bundle's hy41-pack",
    ),
    # =========================================================================
    # Group 2: Official Tenstorrent Engineer tt-model-catalog Bundles (vLLM / v5.1)
    # =========================================================================
    CatalogEntry(
        alias="qwen3.8-27b-qb2-vllm",
        aliases=("qwen3.8-27b-QB2", "moconnor/qwen3.8-27b-QB2"),
        repo_id="moconnor/qwen3.8-27b-QB2",
        base_model="Qwen/Qwen3.8-27B",
        hardware="4x Blackhole QB2 (1x4 mesh)",
        quantization="vLLM + DFlash2",
        max_ctx=131072,
        kind="tt-model-catalog",
        mode="autoregressive",
        group="official-catalog",
        notes="QuietBox 2 (1x4 mesh) vLLM + DFlash2 bundle",
    ),
    CatalogEntry(
        alias="gpt-oss-120b-blackhole-fast",
        aliases=("gpt-oss-120b-fast",),
        repo_id="jashansinghTT/gpt-oss-120b-blackhole-fast",
        base_model="openai/gpt-oss-120b",
        hardware="4x Blackhole (P150x4 / QB2)",
        quantization="Fused Blackhole MoE",
        max_ctx=131072,
        kind="tt-model-catalog",
        mode="autoregressive",
        group="official-catalog",
        notes="Fast 4-chip Blackhole GPT-OSS-120B bundle (~246 tok/s c=1 fused decode, 3.8x vs baseline vLLM)",
    ),
    CatalogEntry(
        alias="gpt-oss-120b-p150x4",
        aliases=("tt-hous/gpt-oss-120b-p150x4",),
        repo_id="tt-hous/gpt-oss-120b",
        base_model="openai/gpt-oss-120b",
        hardware="4x Blackhole P150x4",
        quantization="tt-model-catalog v5.1",
        max_ctx=131072,
        kind="tt-model-catalog",
        mode="autoregressive",
        group="official-catalog",
        notes="4-chip Blackhole P150x4 bundle for openai/gpt-oss-120b",
    ),
    CatalogEntry(
        alias="gpt-oss-20b-p150",
        aliases=("tt-hous/gpt-oss-20b-p150", "gpt-oss-20b"),
        repo_id="tt-hous/gpt-oss-20b",
        base_model="openai/gpt-oss-20b",
        hardware="1x/2x Blackhole (P150 / P150x2)",
        quantization="tt-model-catalog v5.1",
        max_ctx=131072,
        kind="tt-model-catalog",
        mode="autoregressive",
        group="official-catalog",
        notes="Single-card P150 / P150x2 bundle for gpt-oss-20b",
    ),
    CatalogEntry(
        alias="muse-glimmer-30b-vllm",
        aliases=("muse-glimmer-30b",),
        repo_id="tt-hous/muse-glimmer-30b",
        base_model="meta-llama/Muse-Glimmer-1.5-30B",
        hardware="Blackhole P150 / P150x2 / P150x4",
        quantization="tt-model-catalog v5.1",
        max_ctx=131072,
        kind="tt-model-catalog",
        mode="autoregressive",
        group="official-catalog",
        notes="Supports P150, P150x2, and P150x4 topologies for interactive agentic coding",
    ),
    CatalogEntry(
        alias="qwen3.8-27b-p150x4",
        aliases=("tt-hous/qwen3.8-27b",),
        repo_id="tt-hous/qwen3.8-27b",
        base_model="Qwen/Qwen3.8-27B",
        hardware="4x Blackhole P150x4",
        quantization="vLLM (tt-model-catalog v5.1)",
        max_ctx=131072,
        kind="tt-model-catalog",
        mode="autoregressive",
        group="official-catalog",
        notes="P150x4 vLLM bundle (131K context, reasoning & tool parsers)",
    ),
    CatalogEntry(
        alias="clef",
        aliases=("tt-hous/clef",),
        repo_id="tt-hous/clef",
        base_model="tt-hous/clef",
        hardware="Blackhole P150 / P150x4",
        quantization="tt-model-catalog",
        max_ctx=32768,
        kind="tt-model-catalog",
        mode="classifier",
        group="official-catalog",
        notes="Decision / classifier port (P150 / P150x4)",
    ),
    CatalogEntry(
        alias="laya",
        aliases=("tt-hous/laya",),
        repo_id="tt-hous/laya",
        base_model="tt-hous/laya",
        hardware="Blackhole P150 / P150x4",
        quantization="tt-model-catalog",
        max_ctx=32768,
        kind="tt-model-catalog",
        mode="classifier",
        group="official-catalog",
        notes="Decision / classifier port (P150 / P150x4)",
    ),
    CatalogEntry(
        alias="laya-typed-decisions",
        aliases=("tt-hous/laya-typed-decisions",),
        repo_id="tt-hous/laya-typed-decisions",
        base_model="tt-hous/laya-typed-decisions",
        hardware="Blackhole P150 / P150x4",
        quantization="tt-model-catalog",
        max_ctx=32768,
        kind="tt-model-catalog",
        mode="classifier",
        group="official-catalog",
        notes="Typed decisions / classifier port (P150 / P150x4)",
    ),
    CatalogEntry(
        alias="kev-9b",
        aliases=("tt-hous/kev-9b",),
        repo_id="tt-hous/kev-9b",
        base_model="tt-hous/kev-9b",
        hardware="Blackhole P150 / P150x4",
        quantization="tt-model-catalog",
        max_ctx=32768,
        kind="tt-model-catalog",
        mode="classifier",
        group="official-catalog",
        notes="Decision / classifier port (P150 / P150x4)",
    ),
    # =========================================================================
    # Group 3: Community tt-model v6 Thin Bundles & Tensix Weights (Xylolabs)
    # =========================================================================
    CatalogEntry(
        alias="xylo-qwen4-35b-a3b",
        aliases=("Qwen4-35B-A3B-tt-model",),
        repo_id="Xylolabs/Qwen4-35B-A3B-tt-model",
        base_model="Qwen/Qwen4-35B-A3B",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (tensix-runner)",
        max_ctx=131072,
        kind="tt-model-v6",
        mode="autoregressive",
        group="community-xylolabs",
        notes="Xylolabs thin v6 bundle (tensix-runner, ttnn==0.83.0)",
    ),
    CatalogEntry(
        alias="xylo-gemma-4-31b-it",
        aliases=("gemma-4-31B-it-tt-model",),
        repo_id="Xylolabs/gemma-4-31B-it-tt-model",
        base_model="google/gemma-4-31B-it",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (tensix-runner)",
        max_ctx=131072,
        kind="tt-model-v6",
        mode="autoregressive",
        group="community-xylolabs",
        notes="Xylolabs thin v6 bundle (tensix-runner, ttnn==0.83.0)",
    ),
    CatalogEntry(
        alias="xylo-qwen3.8-27b",
        aliases=("Qwen3.8-27B-tt-model",),
        repo_id="Xylolabs/Qwen3.8-27B-tt-model",
        base_model="Qwen/Qwen3.8-27B",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (tensix-runner)",
        max_ctx=131072,
        kind="tt-model-v6",
        mode="autoregressive",
        group="community-xylolabs",
        notes="Xylolabs thin v6 bundle (tensix-runner, ttnn==0.83.0)",
    ),
    CatalogEntry(
        alias="xylo-muse-glimmer-1.5-30b",
        aliases=("Muse-Glimmer-1.5-30B-tt-model",),
        repo_id="Xylolabs/Muse-Glimmer-1.5-30B-tt-model",
        base_model="meta-llama/Muse-Glimmer-1.5-30B",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (tensix-runner)",
        max_ctx=131072,
        kind="tt-model-v6",
        mode="autoregressive",
        group="community-xylolabs",
        notes="Xylolabs thin v6 bundle (tensix-runner, ttnn==0.83.0)",
    ),
    CatalogEntry(
        alias="xylo-glm-4.7-flash",
        aliases=("GLM-4.7-Flash-tt-model",),
        repo_id="Xylolabs/GLM-4.7-Flash-tt-model",
        base_model="zai-org/GLM-4.7-Flash",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (tensix-runner)",
        max_ctx=131072,
        kind="tt-model-v6",
        mode="autoregressive",
        group="community-xylolabs",
        notes="Xylolabs thin v6 bundle (tensix-runner, ttnn==0.83.0)",
    ),
    CatalogEntry(
        alias="xylo-hy-mt3-30b-a3b",
        aliases=("Hy-MT3-30B-A3B-tt-model",),
        repo_id="Xylolabs/Hy-MT3-30B-A3B-tt-model",
        base_model="tencent/Hy-MT3-30B-A3B",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (tensix-runner)",
        max_ctx=131072,
        kind="tt-model-v6",
        mode="autoregressive",
        group="community-xylolabs",
        notes="Xylolabs thin v6 bundle (tensix-runner, ttnn==0.83.0)",
    ),
    CatalogEntry(
        alias="xylo-raon-1-mini",
        aliases=("Raon-1-mini-tt-model",),
        repo_id="Xylolabs/Raon-1-mini-tt-model",
        base_model="Raon-1-mini",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (tensix-runner)",
        max_ctx=131072,
        kind="tt-model-v6",
        mode="autoregressive",
        group="community-xylolabs",
        notes="Xylolabs thin v6 bundle (tensix-runner, ttnn==0.83.0)",
    ),
    CatalogEntry(
        alias="xylo-ornith-1.5-9b",
        aliases=("Ornith-1.5-9B-tt-model",),
        repo_id="Xylolabs/Ornith-1.5-9B-tt-model",
        base_model="Ornith-1.5-9B",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (tensix-runner)",
        max_ctx=131072,
        kind="tt-model-v6",
        mode="autoregressive",
        group="community-xylolabs",
        notes="Xylolabs thin v6 bundle (tensix-runner, ttnn==0.83.0)",
    ),
    CatalogEntry(
        alias="xylo-qwen3-32b",
        aliases=("Qwen3-32B-tt-model",),
        repo_id="Xylolabs/Qwen3-32B-tt-model",
        base_model="Qwen/Qwen3-32B",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (tensix-runner)",
        max_ctx=131072,
        kind="tt-model-v6",
        mode="autoregressive",
        group="community-xylolabs",
        notes="Xylolabs thin v6 bundle (tensix-runner, ttnn==0.83.0)",
    ),
    CatalogEntry(
        alias="xylo-qwen3.5-27b",
        aliases=("Qwen3.5-27B-tt-model",),
        repo_id="Xylolabs/Qwen3.5-27B-tt-model",
        base_model="Qwen/Qwen3.5-27B",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (tensix-runner)",
        max_ctx=131072,
        kind="tt-model-v6",
        mode="autoregressive",
        group="community-xylolabs",
        notes="Xylolabs thin v6 bundle (tensix-runner, ttnn==0.83.0)",
    ),
    CatalogEntry(
        alias="xylo-qwen3-vl-8b",
        aliases=("Qwen3-VL-8B-Instruct-tt-model",),
        repo_id="Xylolabs/Qwen3-VL-8B-Instruct-tt-model",
        base_model="Qwen/Qwen3-VL-8B-Instruct",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (tensix-runner)",
        max_ctx=131072,
        kind="tt-model-v6",
        mode="vision",
        group="community-xylolabs",
        notes="Xylolabs thin v6 VLM bundle (tensix-runner, ttnn==0.83.0)",
    ),
    CatalogEntry(
        alias="xylo-paddleocr-vl-1.8",
        aliases=("PaddleOCR-VL-1.8-Tenstorrent-Tensix",),
        repo_id="Xylolabs/PaddleOCR-VL-1.8-Tenstorrent-Tensix",
        base_model="PaddlePaddle/PaddleOCR-VL",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (Tensix)",
        max_ctx=32768,
        kind="tensix-weights",
        mode="vision",
        group="community-xylolabs",
        notes="Vision/OCR Tensix weights",
    ),
    CatalogEntry(
        alias="xylo-granite-docling-v2-2b",
        aliases=("granite-docling-v2-2b-Tenstorrent-Tensix",),
        repo_id="Xylolabs/granite-docling-v2-2b-Tenstorrent-Tensix",
        base_model="ibm-granite/granite-docling-v2-2b",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (Tensix)",
        max_ctx=32768,
        kind="tensix-weights",
        mode="vision",
        group="community-xylolabs",
        notes="Vision/OCR Tensix weights",
    ),
    CatalogEntry(
        alias="xylo-clef-2",
        aliases=("clef-2-Tenstorrent-Tensix",),
        repo_id="Xylolabs/clef-2-Tenstorrent-Tensix",
        base_model="clef-2",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (Tensix)",
        max_ctx=32768,
        kind="tensix-weights",
        mode="vision",
        group="community-xylolabs",
        notes="Vision/OCR Tensix weights",
    ),
    CatalogEntry(
        alias="xylo-qwen3-tts-0.6b",
        aliases=("Qwen3-TTS-12Hz-0.6B-Base-Tenstorrent-Tensix",),
        repo_id="Xylolabs/Qwen3-TTS-12Hz-0.6B-Base-Tenstorrent-Tensix",
        base_model="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        hardware="1x Blackhole P150",
        quantization="BFP4/BFP8 (Tensix)",
        max_ctx=32768,
        kind="tensix-weights",
        mode="audio",
        group="community-xylolabs",
        notes="Audio/TTS Tensix weights",
    ),
)

HF_SYNC_AUTHORS: Tuple[str, ...] = ("moconnor", "tt-hous", "apbernalTT", "jashansinghTT")


def default_synced_catalog_path(cache_dir: Optional[Path] = None) -> Path:
    base = (cache_dir or default_bundle_cache()).expanduser()
    return base.parent / "hf-catalog.json"


def load_synced_catalog(path: Optional[Path] = None, cache_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    p = (path or default_synced_catalog_path(cache_dir)).expanduser()
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        entries = data.get("entries", [])
        return entries if isinstance(entries, list) else []
    except Exception:
        return []


def _classify_hf_repo(repo_id: str, tags: Iterable[str]) -> Tuple[str, str]:
    low = repo_id.lower()
    tag_set = {str(t).lower() for t in tags}
    if low.endswith("-regen") or "regen" in tag_set:
        return "baremetal", "baremetal-regen"
    if low.endswith("-ttq") or "ttq" in tag_set:
        return "ttq-weights", "baremetal-regen"
    if low.startswith("xylolabs/"):
        kind = "tt-model-v6" if low.endswith("-tt-model") else "tensix-weights"
        return kind, "community-xylolabs"
    return "tt-model-catalog", "official-catalog"


def sync_hf_catalog(
    *,
    cache_dir: Optional[Path] = None,
    out_path: Optional[Path] = None,
    authors: Iterable[str] = HF_SYNC_AUTHORS,
    include_community: bool = False,
    timeout: float = 15.0,
    fetcher: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Query the live Hugging Face Hub API for regen, tt-model-catalog, and author .ttq repos and cache them."""

    def _default_fetch(url: str) -> Any:
        req = urllib.request.Request(url, headers={"User-Agent": "ttmx-catalog-sync/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    fetch = fetcher or _default_fetch
    queries: List[Tuple[str, str]] = [
        ("tag:regen", "https://huggingface.co/api/models?filter=regen&limit=100"),
        ("tag:tt-model-catalog", "https://huggingface.co/api/models?filter=tt-model-catalog&limit=200"),
    ]
    author_list = list(authors)
    if include_community and "Xylolabs" not in author_list:
        author_list.append("Xylolabs")
    for author in author_list:
        q_author = urllib.parse.quote(author, safe="")
        queries.append((f"author:{author}", f"https://huggingface.co/api/models?author={q_author}&limit=100"))

    builtin_ids = {e.repo_id.lower() for e in BUILTIN_BUNDLES}
    merged: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []

    for label, url in queries:
        try:
            rows = fetch(url)
            if not isinstance(rows, list):
                continue
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            continue
        for item in rows:
            if not isinstance(item, dict):
                continue
            repo_id = str(item.get("id") or "").strip()
            if not repo_id:
                continue
            key = repo_id.lower()
            tags = [str(t) for t in (item.get("tags") or []) if isinstance(t, str)]
            kind, group = _classify_hf_repo(repo_id, tags)
            rec = merged.get(key)
            if rec is None:
                merged[key] = {
                    "repo_id": repo_id,
                    "kind": kind,
                    "group": group,
                    "tags": sorted(set(tags)),
                    "sources": [label],
                    "downloads": int(item.get("downloads") or 0),
                    "likes": int(item.get("likes") or 0),
                    "in_builtin": key in builtin_ids,
                }
            else:
                if label not in rec["sources"]:
                    rec["sources"].append(label)
                rec["tags"] = sorted(set(rec["tags"]) | set(tags))

    entries = sorted(merged.values(), key=lambda r: (r["group"], r["repo_id"].lower()))
    payload = {
        "synced_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "total": len(entries),
        "new_count": sum(1 for e in entries if not e["in_builtin"]),
        "errors": errors,
        "entries": entries,
    }
    dest = (out_path or default_synced_catalog_path(cache_dir)).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    payload["path"] = str(dest)
    return payload


def lookup_catalog(name: str) -> Optional[CatalogEntry]:
    key = name.strip().lower()
    for entry in BUILTIN_BUNDLES:
        if key == entry.alias.lower() or key == entry.repo_id.lower() or key in {a.lower() for a in entry.aliases}:
            return entry
    return None


def is_bundle_dir(path: Path) -> bool:
    """True if path is a ttx.bundle/v1, tt-model/v5.1, tt-model/v6, or tt-regen/v1 bundle directory."""
    if not path.is_dir():
        return False
    if (path / "tt-bundle.yaml").is_file():
        return True
    if (path / "tt_kernel_manifest.json").is_file():
        return True
    if (path / "run.sh").is_file() and (path / "PROVENANCE.json").is_file():
        return True
    return False


def list_catalog(cache_dir: Optional[Path] = None, *, group: Optional[str] = None) -> List[Dict[str, Any]]:
    base = (cache_dir or default_bundle_cache()).expanduser()
    out: List[Dict[str, Any]] = []
    for entry in BUILTIN_BUNDLES:
        if group and entry.group != group:
            continue
        installed = is_bundle_dir(base / repo_id_to_dirname(entry.repo_id))
        out.append(entry.to_dict(installed=installed))
    return out


def default_bundle_cache() -> Path:
    env = os.environ.get("TTMX_BUNDLE_CACHE", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "ttmx" / "bundles"


def repo_id_to_dirname(repo_id: str) -> str:
    return repo_id.strip().strip("/").replace("/", "--")


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Minimal dependency-free YAML parser covering ttx.bundle/v1 manifests.

    Uses PyYAML if installed, otherwise parses nested mappings and lists cleanly.
    """
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        pass

    root: Dict[str, Any] = {}
    stack: List[tuple[int, Any]] = [(-1, root)]

    def _coerce(val: str) -> Any:
        s = val.strip()
        if not s:
            return ""
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return s[1:-1]
        low = s.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low in ("null", "~"):
            return None
        try:
            return int(s)
        except ValueError:
            pass
        try:
            return float(s)
        except ValueError:
            pass
        return s

    lines = text.splitlines()
    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if stripped.startswith("- "):
            item = _coerce(stripped[2:])
            if isinstance(parent, list):
                parent.append(item)
            continue

        if ":" not in stripped:
            continue
        key, _, rest = stripped.partition(":")
        key = key.strip()
        rest = rest.strip()
        if rest:
            if isinstance(parent, dict):
                parent[key] = _coerce(rest)
        else:
            # Peek next non-empty line to decide list vs dict
            next_is_list = False
            for nxt in lines[idx + 1:]:
                ns = nxt.strip()
                if not ns or ns.startswith("#"):
                    continue
                next_is_list = ns.startswith("- ")
                break
            container: Any = [] if next_is_list else {}
            if isinstance(parent, dict):
                parent[key] = container
            stack.append((indent, container))
    return root


@dataclass
class BundleManifest:
    spec: str
    name: str
    bundle_dir: Path
    description: str = ""
    homepage: str = ""
    kind: str = "baremetal"
    arch: str = "blackhole"
    devices: int = 1
    topology: str = "P150"
    max_model_len: int = 32768
    max_num_seqs: int = 1
    weights_repo_id: str = ""
    runtime_binary: str = ""
    default_profile: str = ""
    serve_command: List[str] = field(default_factory=list)
    health_path: str = "/health"
    ctx_flag: str = "--max-ctx"
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_diffusion(self) -> bool:
        rb = self.runtime_binary.lower()
        if "libdg_regen.so" in rb or "dg-run" in rb:
            return True
        if (self.bundle_dir / "runtime" / "libdg_regen.so").is_file():
            return True
        return "diffusion" in self.name.lower()

    @property
    def chip_engine(self) -> str:
        """What runs on the chips, for `chips.prepare`."""
        if self.kind in ("ttnn", "tt-model-container"):
            return TT_METAL
        lib = Path(self.runtime_binary).name
        return lib if lib.endswith(".so") else self.name

    @property
    def ignores_api_key(self) -> bool:
        """A bare-metal server binary without the key support that newer tt-lab engines have."""
        return self._server_binary_contains(b"TTX_API_KEY") is False

    @property
    def has_deep_idle(self) -> bool:
        """A bare-metal server binary with NemoChonk's deep idle mode, which hangs the chips on the next request."""
        return self._server_binary_contains(b"--idle-stage2-sec") is True

    def _server_binary_contains(self, text: bytes) -> Optional[bool]:
        """None when the bundle has no bare-metal server binary of its own."""
        binary = self.bundle_dir / self.runtime_binary
        if self.kind != "baremetal" or binary.suffix == ".so" or not self.runtime_binary or not binary.is_file():
            return None
        with open(binary, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return data.find(text) >= 0

    @property
    def needs_install(self) -> bool:
        return (self.bundle_dir / "install.sh").is_file() and not (self.bundle_dir / "venv" / "bin" / "python").is_file()

    def to_summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "spec": self.spec,
            "kind": self.kind,
            "arch": self.arch,
            "devices": self.devices,
            "topology": self.topology,
            "max_model_len": self.max_model_len,
            "is_diffusion": self.is_diffusion,
            "needs_install": self.needs_install,
            "weights_repo_id": self.weights_repo_id,
            "bundle_dir": str(self.bundle_dir),
        }


def load_bundle_manifest(bundle_dir: Path) -> BundleManifest:
    manifest_path = bundle_dir / "tt-bundle.yaml"
    if manifest_path.is_file():
        data = _parse_simple_yaml(manifest_path.read_text(encoding="utf-8"))
        weights = data.get("weights") if isinstance(data.get("weights"), dict) else {}
        runtime = data.get("runtime") if isinstance(data.get("runtime"), dict) else {}
        serve = data.get("serve") if isinstance(data.get("serve"), dict) else {}
        cmd_raw = serve.get("command")
        serve_cmd = [str(x) for x in cmd_raw] if isinstance(cmd_raw, list) else []
        return BundleManifest(
            spec=str(data.get("spec", "ttx.bundle/v1")),
            name=str(data.get("name", bundle_dir.name)),
            bundle_dir=bundle_dir.resolve(),
            description=str(data.get("description", "")),
            homepage=str(data.get("homepage", "")),
            kind=str(data.get("kind", "baremetal")),
            arch=str(data.get("arch", "blackhole")),
            devices=int(data.get("devices", 1)),
            topology=str(data.get("topology", "P150")),
            max_model_len=int(data.get("max_model_len", 32768)),
            max_num_seqs=int(data.get("max_num_seqs", 1)),
            weights_repo_id=str(weights.get("repo_id", "")),
            runtime_binary=str(runtime.get("binary", "")),
            default_profile=str(data.get("default_profile", "")),
            serve_command=serve_cmd,
            health_path=str(serve.get("health_path", "/health")),
            ctx_flag=str(serve.get("ctx_flag", "--max-ctx")),
            raw=data,
        )

    # Support Tenstorrent `tt_kernel_manifest.json` bundles (v6 thin TT-NN venv bundles & v5.1 container bundles)
    km_path = bundle_dir / "tt_kernel_manifest.json"
    is_baremetal_regen = (bundle_dir / "runtime" / "tt-lab").is_file() or (bundle_dir / "bin" / "tt-lab").is_file()
    if km_path.is_file() and not is_baremetal_regen:
        km: Dict[str, Any] = {}
        try:
            km = json.loads(km_path.read_text(encoding="utf-8"))
        except Exception:
            km = {}
        bcfg: Dict[str, Any] = {}
        bcfg_p = bundle_dir / "bundle_config.json"
        if bcfg_p.is_file():
            try:
                bcfg = json.loads(bcfg_p.read_text(encoding="utf-8"))
            except Exception:
                bcfg = {}
        schema = str(km.get("schema_version") or "6")
        mesh = km.get("mesh") if isinstance(km.get("mesh"), dict) else {}
        res = km.get("resources") if isinstance(km.get("resources"), dict) else {}
        weights = km.get("weights") if isinstance(km.get("weights"), dict) else {}
        container = km.get("container") if isinstance(km.get("container"), dict) else {}
        devices = int(bcfg.get("chips") or mesh.get("devices") or km.get("device_count") or 1)
        topo = str(bcfg.get("mesh_topology") or mesh.get("topology") or ("P300x2" if devices >= 4 else "P150"))
        max_len = int(bcfg.get("max_seq") or res.get("max_model_len") or 32768)
        weights_id = str(bcfg.get("weights_repo") or weights.get("repo_id") or "")
        has_run_sh = (bundle_dir / "run.sh").is_file()
        is_container = (not has_run_sh) and (bool(container) or (bundle_dir / "image").is_dir())
        engine_desc = str(bcfg.get("engine") or container.get("kind") or "ttnn")
        return BundleManifest(
            spec=f"tt-model/v{schema}",
            name=str(km.get("name") or bcfg.get("bundle_name") or bundle_dir.name),
            bundle_dir=bundle_dir.resolve(),
            description=f"Tenstorrent TT-NN bundle ({engine_desc})",
            kind="tt-model-container" if is_container else "ttnn",
            arch=str(km.get("arch") or "blackhole"),
            devices=devices,
            topology=topo,
            max_model_len=max_len,
            max_num_seqs=int(res.get("max_num_seqs") or 1),
            weights_repo_id=weights_id,
            runtime_binary="venv/bin/python" if has_run_sh else str((container.get("image") or {}).get("tag", "")),
            serve_command=["{bundle_dir}/run.sh", "--host", "{host}", "--port", "{port}"] if has_run_sh else [],
            health_path="/health",
            ctx_flag="--max-model-len" if has_run_sh else "",
            raw=km,
        )

    # Support community `tt-regen` bundles (run.sh + PROVENANCE.json / runtime/tt-lab)
    if (bundle_dir / "run.sh").is_file():
        prov: Dict[str, Any] = {}
        prov_p = bundle_dir / "PROVENANCE.json"
        if prov_p.is_file():
            try:
                prov = json.loads(prov_p.read_text(encoding="utf-8"))
            except Exception:
                prov = {}
        hw = str(prov.get("hardware", ""))
        is_qb2 = "qb2" in bundle_dir.name.lower() or "quietbox" in hw.lower() or "p300" in hw.lower()
        weights_id = ""
        if isinstance(prov.get("weights"), dict):
            weights_id = str(prov["weights"].get("repo_id", ""))
        elif isinstance(prov.get("model"), str):
            weights_id = str(prov["model"])
        return BundleManifest(
            spec="tt-regen/v1",
            name=bundle_dir.name,
            bundle_dir=bundle_dir.resolve(),
            description=str(prov.get("engine", "Tenstorrent bare-metal regen bundle")),
            kind="baremetal",
            arch="blackhole",
            devices=4 if is_qb2 else 1,
            topology="P300x2" if is_qb2 else "P150",
            max_model_len=int(prov.get("max_model_len", 131072)),
            weights_repo_id=weights_id,
            runtime_binary="runtime/tt-lab" if (bundle_dir / "runtime" / "tt-lab").is_file() else "bin/tt-lab",
            serve_command=["{bundle_dir}/run.sh", "--host", "{host}", "--port", "{port}"],
            health_path="/health",
            ctx_flag="",
            raw=prov,
        )

    raise FileNotFoundError(f"Missing tt-bundle.yaml or run.sh in {bundle_dir}")


def ensure_bundle_venv(manifest: BundleManifest) -> int:
    """Run a bundle's `install.sh` if it ships one and its isolated `venv/` is not built yet."""
    if not manifest.needs_install:
        return 0
    install_sh = manifest.bundle_dir / "install.sh"
    install_sh.chmod(install_sh.stat().st_mode | 0o111)
    try:
        return subprocess.call(["bash", str(install_sh)], cwd=str(manifest.bundle_dir))
    except KeyboardInterrupt:
        return 130


def pull_bundle(
    repo_id: str,
    *,
    cache_dir: Optional[Path] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    with_weights: bool = False,
    run_install: bool = True,
) -> BundleManifest:
    """Download a ttx.bundle/v1 or tt-regen/v1 model bundle from HuggingFace (accepts catalog alias or HF repo_id)."""
    cat = lookup_catalog(repo_id)
    if cat is not None:
        repo_id = cat.repo_id
    base = (cache_dir or default_bundle_cache()).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    dest = base / repo_id_to_dirname(repo_id)
    dest.mkdir(parents=True, exist_ok=True)

    def _download_repo(target_repo: str, local_dir: Optional[Path], rev: Optional[str]) -> None:
        try:
            from huggingface_hub import snapshot_download  # type: ignore

            kwargs: Dict[str, Any] = {"repo_id": target_repo, "revision": rev, "token": token}
            if local_dir is not None:
                kwargs["local_dir"] = str(local_dir)
            snapshot_download(**kwargs)
            return
        except ImportError:
            pass

        hf_bin = shutil.which("hf") or shutil.which("huggingface-cli")
        if not hf_bin:
            raise RuntimeError(
                "Neither huggingface_hub Python package nor 'hf' CLI is available; "
                "install huggingface_hub (`pip install huggingface_hub`)."
            )
        cmd = [hf_bin, "download", target_repo]
        if local_dir is not None:
            cmd.extend(["--local-dir", str(local_dir)])
        if rev:
            cmd.extend(["--revision", rev])
        subprocess.run(cmd, check=True)

    _download_repo(repo_id, dest, revision)

    for script_name in ("run.sh", "install.sh"):
        sp = dest / script_name
        if sp.is_file():
            sp.chmod(sp.stat().st_mode | 0o111)
    for exe in (dest / "runtime").glob("*"):
        if exe.is_file() and not exe.name.endswith(".so"):
            exe.chmod(exe.stat().st_mode | 0o111)

    manifest = load_bundle_manifest(dest)
    if run_install and manifest.needs_install:
        rc = ensure_bundle_venv(manifest)
        if rc != 0:
            raise RuntimeError(f"Bundle install.sh failed with exit code {rc} in {dest}")
    if with_weights:
        weights_repo = manifest.weights_repo_id or (cat.weights_repo_id if cat is not None else "")
        if weights_repo and "/" in weights_repo:
            _download_repo(weights_repo, None, None)
    return manifest


def list_bundles(cache_dir: Optional[Path] = None) -> List[BundleManifest]:
    base = (cache_dir or default_bundle_cache()).expanduser()
    if not base.is_dir():
        return []
    out: List[BundleManifest] = []
    for child in sorted(base.iterdir()):
        if is_bundle_dir(child):
            try:
                out.append(load_bundle_manifest(child))
            except Exception:
                continue
    return out


def resolve_bundle(
    target: str,
    *,
    cache_dir: Optional[Path] = None,
    auto_pull: bool = False,
    revision: Optional[str] = None,
) -> Optional[BundleManifest]:
    """Resolve a local bundle dir, catalog alias, cached bundle name/repo_id, or pull from HF if auto_pull=True."""
    p = Path(target).expanduser()
    if is_bundle_dir(p):
        return load_bundle_manifest(p)

    cat = lookup_catalog(target)
    effective_target = cat.repo_id if cat is not None else target

    base = (cache_dir or default_bundle_cache()).expanduser()
    cand = base / repo_id_to_dirname(effective_target)
    if is_bundle_dir(cand):
        return load_bundle_manifest(cand)

    for b in list_bundles(base):
        if b.name == target or b.weights_repo_id == target or b.name == effective_target:
            return b

    if auto_pull and "/" in effective_target and not effective_target.startswith(("/", ".", "~")):
        return pull_bundle(effective_target, cache_dir=base, revision=revision)
    return None


def remove_bundle(target: str, *, cache_dir: Optional[Path] = None) -> bool:
    base = (cache_dir or default_bundle_cache()).expanduser()
    b = resolve_bundle(target, cache_dir=base, auto_pull=False)
    if b is None:
        return False
    # Safety: only delete inside cache_dir
    try:
        b.bundle_dir.resolve().relative_to(base.resolve())
    except ValueError:
        return False
    shutil.rmtree(b.bundle_dir)
    return True


def remembered_weights(manifest: BundleManifest, store: Optional[Path] = None) -> str:
    store = store or Path("~/.cache/ttmx/weights.json").expanduser()
    return json.loads(store.read_text(encoding="utf-8")).get(manifest.name, "") if store.is_file() else ""


def bundle_weights_args(manifest: BundleManifest, weights: str = "", store: Optional[Path] = None) -> List[str]:
    """run.sh arguments for the weights directory: `weights`, which is remembered, or the one remembered before."""
    store = store or Path("~/.cache/ttmx/weights.json").expanduser()
    known: Dict[str, str] = json.loads(store.read_text(encoding="utf-8")) if store.is_file() else {}
    weights_dir = weights or remembered_weights(manifest, store)
    if not weights_dir:
        return []
    path = Path(weights_dir).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"weights directory {path} does not exist: pass --weights DIR")
    run = manifest.bundle_dir / "run.sh"
    text = run.read_text(encoding="utf-8") if run.is_file() else ""
    flag = next((f for f in ("--packed-dir", "--model-dir") if re.search(rf"^\s*{f}\)", text, re.M)), None)
    if flag is None:
        raise ValueError(f"{manifest.name} does not take --weights: see its README for where it looks for them")
    if weights:
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text(json.dumps({**known, manifest.name: str(path)}, indent=2), encoding="utf-8")
    return [flag, str(path)]


def build_bundle_serve_cmd(
    manifest: BundleManifest,
    *,
    host: str,
    port: int,
    served_name: str = "",
    max_ctx: Optional[int] = None,
    extra_args: Optional[List[str]] = None,
) -> List[str]:
    """Expand tt-bundle.yaml serve.command placeholders."""
    name = served_name or manifest.weights_repo_id or manifest.name
    subs = {
        "bundle_dir": str(manifest.bundle_dir),
        "cache_dir": str(manifest.bundle_dir),
        "host": host,
        "port": str(port),
        "name": name,
    }
    if manifest.serve_command:
        cmd = [part.format(**subs) for part in manifest.serve_command]
    else:
        cmd = [
            str(manifest.bundle_dir / "run.sh"),
            "--host",
            host,
            "--port",
            str(port),
            "--model-name",
            name,
            "--model-dir",
            str(manifest.bundle_dir),
        ]
    if max_ctx is not None and manifest.ctx_flag:
        cmd.extend([manifest.ctx_flag, str(max_ctx)])
    if manifest.has_deep_idle:
        cmd.extend(["--idle-stage2-sec", "0"])  # never
    if extra_args:
        cmd.extend(extra_args)
    return cmd
