# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Pinned tt-metal / container image metadata owned exclusively by ttmx.backend.ttnn."""
from __future__ import annotations

# Default pin: tt-metal v0.86.0-dev20261221 (33a2dc1c), switched after Q1+Q4 switch gates passed.
PINNED_IMAGE = (
    "ghcr.io/tenstorrent/tt-metal/"
    "tt-metalium-ubuntu-22.04-release-amd64"
    "@sha256:44e142d934b709a7a91290e68c2fc2d44aab2a601003bc865367fc2830b1bfd4"
)
TT_METAL_COMMIT = "33a2dc1c"
CONTAINER_PYTHON = "/opt/venv/bin/python3"

# Previous pin retained for `--tt-metal-pin pinned` compatibility and A/B regression testing.
LEGACY_PINNED_IMAGE = (
    "ghcr.io/tenstorrent/tt-inference-server/"
    "vllm-tt-metal-src-release-ubuntu-22.04-amd64"
    "@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe"
)
LEGACY_TT_METAL_COMMIT = "8c48a109"
LEGACY_CONTAINER_PYTHON = "/home/container_app_user/tt-metal/python_env/bin/python"

PINS = {
    "cand": {"image": PINNED_IMAGE, "commit": TT_METAL_COMMIT, "python": CONTAINER_PYTHON},
    "pinned": {"image": LEGACY_PINNED_IMAGE, "commit": LEGACY_TT_METAL_COMMIT, "python": LEGACY_CONTAINER_PYTHON},
}
