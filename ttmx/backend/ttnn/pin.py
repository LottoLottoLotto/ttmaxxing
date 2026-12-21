# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Pinned tt-metal / container image metadata owned exclusively by ttmx.backend.ttnn."""
from __future__ import annotations

PINNED_IMAGE = (
    "ghcr.io/tenstorrent/tt-inference-server/"
    "vllm-tt-metal-src-release-ubuntu-22.04-amd64"
    "@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe"
)
TT_METAL_COMMIT = "8c48a109"
CONTAINER_PYTHON = "/home/container_app_user/tt-metal/python_env/bin/python"
