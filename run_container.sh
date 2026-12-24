#!/usr/bin/env bash
set -euo pipefail

# Safe detached container runner for NemoChonk-TT on 2x P300c (STOCK tt-metal ONLY, no overlay).
# Optional first flag: --tt-metal-pin {cand|pinned} (default: cand = v0.86.0-dev20261221 / 33a2dc1c).
PIN="cand"
if [ "${1:-}" = "--tt-metal-pin" ]; then
  PIN="${2:?pin value required (pinned|cand)}"
  shift 2
fi

TAG="${1:?tag required}"
TIMEOUT_S="${2:?timeout_sec required}"
SCRIPT="${3:?script required}"
shift 3

RAW_DIR="/home/ttuser/work/nemochonk/raw"
if [ "$PIN" = "cand" ]; then
  IMAGE="ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64@sha256:44e142d934b709a7a91290e68c2fc2d44aab2a601003bc865367fc2830b1bfd4"
  MGD="/opt/venv/lib/python3.10/site-packages/ttnn/tt_metal/fabric/mesh_graph_descriptors/p300_x2_mesh_graph_descriptor.textproto"
  PY="/opt/venv/bin/python3"
  KCACHE_DIR="/home/ttuser/work/scratch/tt_metal_cache_cand"
  KCACHE_MOUNT="/root/.cache/tt-metal-cache"
  EXTRA_PYPATH="/home/ttuser/work/scratch/tt_cand_pydeps:/home/ttuser/work/nemochonk:/workspace/glimmer-tt"
  EXTRA_ENV=(-e TT_METAL_TRACE_ALLOC_TRACKING=1 -e TT_METAL_TRACE_ALLOC_TRACEBACKS=1 -e NEMOCHONK_STOCK_CACHE=/home/ttuser/work/scratch/nemochonk_tt_cache_cand -e NEMOCHONK_K1_CACHE=/home/ttuser/work/scratch/nemochonk_k1_cache_cand)
else
  IMAGE="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe"
  MGD="/home/container_app_user/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p300_x2_mesh_graph_descriptor.textproto"
  PY="/home/container_app_user/tt-metal/python_env/bin/python3"
  KCACHE_DIR="/home/ttuser/work/scratch/tt_metal_cache"
  KCACHE_MOUNT="/home/container_app_user/.cache/tt-metal-cache"
  EXTRA_PYPATH="/home/container_app_user/tt-metal:/home/ttuser/work/nemochonk:/workspace/glimmer-tt"
  EXTRA_ENV=()
fi
mkdir -p "$RAW_DIR" "$KCACHE_DIR" /home/ttuser/work/scratch/nemochonk_tt_cache_cand /home/ttuser/work/scratch/nemochonk_k1_cache_cand

# 0. Mechanical static pre-flight: refuse to launch if raw trace APIs or swallowed device exceptions exist
python3 /home/ttuser/work/nemochonk/preflight_check.py "/home/ttuser/work/nemochonk/${SCRIPT}"

# 1. Confirm all 4 Tenstorrent pids files are empty
for i in 0 1 2 3; do
  if [ -s "/proc/driver/tenstorrent/$i/pids" ]; then
    echo "ABORT: /proc/driver/tenstorrent/$i/pids is non-empty:"
    cat "/proc/driver/tenstorrent/$i/pids"
    exit 90
  fi
done

CNAME="nemochonk_${TAG}_$$"
LOG_FILE="${RAW_DIR}/${TAG}.log"
TELEM_FILE="${RAW_DIR}/${TAG}_telemetry.txt"

echo "=== Starting container ${CNAME} (timeout=${TIMEOUT_S}s, ttnn=${PIN}) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" | tee "$LOG_FILE"

CID=$(docker run -d --name "$CNAME" \
  --device=/dev/tenstorrent:/dev/tenstorrent \
  --volume=/dev/hugepages-1G:/dev/hugepages-1G \
  --volume=/home/ttuser/work:/home/ttuser/work \
  --volume=/home/ttuser/work/nemochonk:/workspace/nemochonk \
  --volume=/home/ttuser/work/glimmer-tt:/workspace/glimmer-tt:ro \
  --volume=/home/ttuser/work/models:/models:ro \
  --volume=/home/ttuser/work/scratch:/scratch \
  --volume="${KCACHE_DIR}:${KCACHE_MOUNT}" \
  --ipc=host \
  -w /home/ttuser/work/nemochonk \
  -e ARCH_NAME=blackhole \
  -e TT_MESH_GRAPH_DESC_PATH="$MGD" \
  -e PYTHONPATH="${EXTRA_PYPATH}" \
  -e NEMOCHONK_BF16_AR="${NEMOCHONK_BF16_AR:-0}" \
  -e NEMOCHONK_ONESHOT_AR="${NEMOCHONK_ONESHOT_AR:-1}" \
  -e TTMX_MOE_DEVICE_TOPK="${TTMX_MOE_DEVICE_TOPK:-0}" \
  -e TTMX_FUSED_WIDE_PREFILL="${TTMX_FUSED_WIDE_PREFILL:-0}" \
  -e TTMX_FUSED_GDP_PREFILL="${TTMX_FUSED_GDP_PREFILL:-0}" \
  -e TTMX_EXPERT_BATCH="${TTMX_EXPERT_BATCH:-0}" \
  -e TTMX_EXPERT_ROWS="${TTMX_EXPERT_ROWS:-0}" \
  -e TTMX_FUSED_FFN_ACT="${TTMX_FUSED_FFN_ACT:-0}" \
  -e TTMX_BATCHED_MINP="${TTMX_BATCHED_MINP:-0}" \
  -e TTMX_PACK_LANES="${TTMX_PACK_LANES:-0}" \
  -e TTMX_FUSED_KV_APPEND="${TTMX_FUSED_KV_APPEND:-0}" \
  -e TTMX_ROW_POOL="${TTMX_ROW_POOL:-0}" \
  -e TTMX_BATCHED_MTP="${TTMX_BATCHED_MTP:-0}" \
  -e TTMX_COUPLED_DRAFTS="${TTMX_COUPLED_DRAFTS:-0}" \
  "${EXTRA_ENV[@]}" \
  --entrypoint "$PY" \
  "$IMAGE" \
  "/home/ttuser/work/nemochonk/${SCRIPT}" "$@")

START_TS=$(date +%s)
EXIT_CODE=0
TIMED_OUT=0

while true; do
  STATE=$(docker inspect -f '{{.State.Running}}' "$CID" 2>/dev/null || echo "false")
  if [ "$STATE" != "true" ]; then
    EXIT_CODE=$(docker inspect -f '{{.State.ExitCode}}' "$CID" 2>/dev/null || echo 1)
    break
  fi
  NOW=$(date +%s)
  ELAPSED=$((NOW - START_TS))
  if [ "$ELAPSED" -ge "$TIMEOUT_S" ]; then
    echo "WATCHDOG: timeout ${TIMEOUT_S}s reached; sending SIGTERM (never SIGKILL)..." | tee -a "$LOG_FILE"
    TIMED_OUT=1
    docker kill --signal=SIGTERM "$CID" >/dev/null 2>&1 || true
    for _ in $(seq 1 60); do
      sleep 2
      ST2=$(docker inspect -f '{{.State.Running}}' "$CID" 2>/dev/null || echo "false")
      if [ "$ST2" != "true" ]; then
        EXIT_CODE=$(docker inspect -f '{{.State.ExitCode}}' "$CID" 2>/dev/null || echo 124)
        break
      fi
    done
    ST3=$(docker inspect -f '{{.State.Running}}' "$CID" 2>/dev/null || echo "false")
    if [ "$ST3" = "true" ]; then
      echo "HUNG: container $CID did NOT exit within 120s of SIGTERM. Leaving it untouched!" | tee -a "$LOG_FILE"
      docker logs "$CID" >> "$LOG_FILE" 2>&1 || true
      exit 99
    fi
    break
  fi
  sleep 2
done

docker logs "$CID" >> "$LOG_FILE" 2>&1 || true
docker rm "$CID" >/dev/null 2>&1 || true

{
  echo "=== Post-run telemetry $(date -u +%Y-%m-%dT%H:%M:%SZ) exit=${EXIT_CODE} timed_out=${TIMED_OUT} ==="
  for i in 0 1 2 3; do
    echo "chip${i} pids: $(cat /proc/driver/tenstorrent/$i/pids 2>/dev/null || true)"
    echo "chip${i} aiclk=$(cat /sys/class/tenstorrent/tenstorrent!$i/tt_aiclk 2>/dev/null || echo NA) heartbeat=$(cat /sys/class/tenstorrent/tenstorrent!$i/tt_heartbeat 2>/dev/null || echo NA) therm_trip=$(cat /sys/class/tenstorrent/tenstorrent!$i/tt_therm_trip_count 2>/dev/null || echo NA)"
  done
  echo "=== tt-smi -s ==="
  /home/ttuser/.tenstorrent-venv/bin/tt-smi -s 2>&1 || true
} > "$TELEM_FILE"

for i in 0 1 2 3; do
  TRIP=$(cat "/sys/class/tenstorrent/tenstorrent!$i/tt_therm_trip_count" 2>/dev/null || echo 0)
  if [ "$TRIP" != "0" ]; then
    echo "THERMAL TRIP DETECTED on chip $i: $TRIP" | tee -a "$LOG_FILE"
    exit 95
  fi
done

echo "=== Finished ${TAG} exit=${EXIT_CODE} log=${LOG_FILE} telem=${TELEM_FILE} ==="
exit "$EXIT_CODE"
