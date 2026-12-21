#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
# Launch TTMaxxing (ttmx) resident engine inside the pinned tt-metal container over stdin/stdout.
set -euo pipefail

IMAGE="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe"
PY="/home/container_app_user/tt-metal/python_env/bin/python"
KCACHE_DIR="${TTMX_KCACHE_DIR:-/home/ttuser/work/scratch/tt_metal_cache}"
CNAME="${TTMX_CONTAINER_NAME:-ttmx_engine_$$}"
mkdir -p "$KCACHE_DIR"

# 1. Static pre-flight check before touching the cards
python3 /home/ttuser/work/nemochonk/preflight_check.py /home/ttuser/work/nemochonk/ttmx/models/nemochonk/adapter.py >&2

# 2. Verify all 4 Blackhole chips are idle
for i in 0 1 2 3; do
  if [ -s "/proc/driver/tenstorrent/$i/pids" ]; then
    echo "ABORT: /proc/driver/tenstorrent/$i/pids is non-empty:" >&2
    cat "/proc/driver/tenstorrent/$i/pids" >&2
    exit 90
  fi
done

# 3. Clean SIGTERM forwarding (never SIGKILL mid-kernel)
_term() {
  if docker ps --format '{{.Names}}' | grep -qx "$CNAME"; then
    docker stop -t 60 "$CNAME" >/dev/null 2>&1 || true
  fi
}
trap _term TERM INT

exec docker run -i --rm --init --name "$CNAME" \
  --device=/dev/tenstorrent:/dev/tenstorrent \
  --volume=/dev/hugepages-1G:/dev/hugepages-1G \
  --volume=/home/ttuser/work:/home/ttuser/work \
  --volume="${KCACHE_DIR}:/home/container_app_user/.cache/tt-metal-cache" \
  --ipc=host \
  -e ARCH_NAME=blackhole \
  -e TT_METAL_HOME=/home/container_app_user/tt-metal \
  -e PYTHONPATH="/home/container_app_user/tt-metal:/home/ttuser/work/nemochonk" \
  -e NEMOCHONK_MODEL_DIR="${NEMOCHONK_MODEL_DIR:-/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview}" \
  -e NEMOCHONK_STOCK_CACHE="${NEMOCHONK_STOCK_CACHE:-/home/ttuser/work/scratch/nemochonk_tt_cache}" \
  -e NEMOCHONK_K1_CACHE="${NEMOCHONK_K1_CACHE:-/home/ttuser/work/scratch/nemochonk_k1_cache}" \
  -e NEMOCHONK_MAX_SEQ_LEN="${NEMOCHONK_MAX_SEQ_LEN:-32768}" \
  -e NEMOCHONK_BFP8_CLASSES="${NEMOCHONK_BFP8_CLASSES:-}" \
  -e NEMOCHONK_REP_SHARED_BFP8="${NEMOCHONK_REP_SHARED_BFP8:-0}" \
  -e NEMOCHONK_Q4_WEIGHTS="${NEMOCHONK_Q4_WEIGHTS:-}" \
  --entrypoint "$PY" \
  "$IMAGE" \
  -m ttmx.engine --adapter nemochonk --max-seq-len "${NEMOCHONK_MAX_SEQ_LEN:-32768}" "$@"
