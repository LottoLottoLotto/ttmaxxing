#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
# Launch TTMaxxing (ttmx) resident engine inside the pinned tt-metal container over stdin/stdout.
set -euo pipefail

TTMX_ROOT="${TTMX_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PIN="${TTMX_TT_METAL_PIN:-cand}"
if [ "$PIN" = "cand" ]; then
  IMAGE="ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64@sha256:44e142d934b709a7a91290e68c2fc2d44aab2a601003bc865367fc2830b1bfd4"
  PY="/opt/venv/bin/python3"
  KCACHE_DIR="${TTMX_KCACHE_DIR:-/home/ttuser/work/scratch/tt_metal_cache_cand}"
  KCACHE_MNT="/root/.cache/tt-metal-cache"
  STOCK_CACHE="${NEMOCHONK_STOCK_CACHE:-/home/ttuser/work/scratch/nemochonk_tt_cache_cand}"
  K1_CACHE="${NEMOCHONK_K1_CACHE:-/home/ttuser/work/scratch/nemochonk_k1_cache_cand}"
  PYPATH="/home/ttuser/work/scratch/tt_cand_pydeps:${TTMX_ROOT}"
  EXTRA_ENV=(-e TT_MESH_GRAPH_DESC_PATH=/opt/venv/lib/python3.10/site-packages/ttnn/tt_metal/fabric/mesh_graph_descriptors/p300_x2_mesh_graph_descriptor.textproto -e TT_METAL_TRACE_ALLOC_TRACKING=1 -e TT_METAL_TRACE_ALLOC_TRACEBACKS=1)
else
  IMAGE="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe"
  PY="/home/container_app_user/tt-metal/python_env/bin/python"
  KCACHE_DIR="${TTMX_KCACHE_DIR:-/home/ttuser/work/scratch/tt_metal_cache}"
  KCACHE_MNT="/home/container_app_user/.cache/tt-metal-cache"
  STOCK_CACHE="${NEMOCHONK_STOCK_CACHE:-/home/ttuser/work/scratch/nemochonk_tt_cache}"
  K1_CACHE="${NEMOCHONK_K1_CACHE:-/home/ttuser/work/scratch/nemochonk_k1_cache}"
  PYPATH="/home/container_app_user/tt-metal:${TTMX_ROOT}"
  EXTRA_ENV=(-e TT_METAL_HOME=/home/container_app_user/tt-metal)
fi
CNAME="${TTMX_CONTAINER_NAME:-ttmx_engine_$$}"
mkdir -p "$KCACHE_DIR" "$STOCK_CACHE" "$K1_CACHE"

# 1. Static pre-flight check before touching the cards
python3 "${TTMX_ROOT}/preflight_check.py" "${TTMX_ROOT}/ttmx/models/nemochonk/adapter.py" >&2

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
  --volume="${KCACHE_DIR}:${KCACHE_MNT}" \
  --ipc=host \
  -e ARCH_NAME=blackhole \
  "${EXTRA_ENV[@]}" \
  -e PYTHONPATH="${PYPATH}" \
  -e NEMOCHONK_MODEL_DIR="${NEMOCHONK_MODEL_DIR:-/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview}" \
  -e NEMOCHONK_STOCK_CACHE="${STOCK_CACHE}" \
  -e NEMOCHONK_K1_CACHE="${K1_CACHE}" \
  -e NEMOCHONK_MAX_SEQ_LEN="${NEMOCHONK_MAX_SEQ_LEN:-32768}" \
  -e NEMOCHONK_PRECISION="${NEMOCHONK_PRECISION:-bfp8}" \
  -e NEMOCHONK_BFP8_CLASSES="${NEMOCHONK_BFP8_CLASSES:-}" \
  -e NEMOCHONK_REP_SHARED_BFP8="${NEMOCHONK_REP_SHARED_BFP8:-0}" \
  -e NEMOCHONK_Q4_WEIGHTS="${NEMOCHONK_Q4_WEIGHTS:-}" \
  -e TTMX_PREFIX_CACHE_GB="${TTMX_PREFIX_CACHE_GB:-64}" \
  -e TTMX_GUESS_THINKING="${TTMX_GUESS_THINKING:-0}" \
  -e TTMX_GROUP_PREFILL="${TTMX_GROUP_PREFILL:-1}" \
  -e TTMX_TRACED_PREFILL="${TTMX_TRACED_PREFILL:-1}" \
  -e TTMX_MOE_DEVICE_TOPK="${TTMX_MOE_DEVICE_TOPK:-0}" \
  -e TTMX_FUSED_WIDE_PREFILL="${TTMX_FUSED_WIDE_PREFILL:-rows}" \
  -e TTMX_FUSED_GDP_PREFILL="${TTMX_FUSED_GDP_PREFILL:-1}" \
  -e TTMX_EXPERT_BATCH="${TTMX_EXPERT_BATCH:-4}" \
  -e TTMX_EXPERT_ROWS="${TTMX_EXPERT_ROWS:-1}" \
  -e TTMX_FUSED_FFN_ACT="${TTMX_FUSED_FFN_ACT:-1}" \
  -e TTMX_BATCHED_MINP="${TTMX_BATCHED_MINP:-1}" \
  -e TTMX_PACK_LANES="${TTMX_PACK_LANES:-1}" \
  -e TTMX_FUSED_KV_APPEND="${TTMX_FUSED_KV_APPEND:-1}" \
  -e TTMX_COUPLED_DRAFTS="${TTMX_COUPLED_DRAFTS:-1}" \
  -e TTMX_BATCHED_MTP="${TTMX_BATCHED_MTP:-1}" \
  --entrypoint "$PY" \
  "$IMAGE" \
  -m ttmx.engine --adapter nemochonk --max-seq-len "${NEMOCHONK_MAX_SEQ_LEN:-32768}" "$@"
