#!/usr/bin/env bash
set -euo pipefail

# Start NemoChonk-Nano-95B OpenAI-compatible server on 127.0.0.1:8000 (pinned STOCK tt-metal image).
PORT="${NEMOCHONK_PORT:-8000}"
CNAME="${NEMOCHONK_CONTAINER_NAME:-nemochonk_openai_server}"
IMAGE="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe"
PY="/home/container_app_user/tt-metal/python_env/bin/python"
KCACHE_DIR="/home/ttuser/work/scratch/tt_metal_cache"
mkdir -p "$KCACHE_DIR"

# 0. Mechanical static pre-flight before touching the cards
python3 /home/ttuser/work/nemochonk/preflight_check.py /home/ttuser/work/nemochonk/server/app.py

for i in 0 1 2 3; do
  if [ -s "/proc/driver/tenstorrent/$i/pids" ]; then
    echo "ABORT: /proc/driver/tenstorrent/$i/pids is non-empty:"
    cat "/proc/driver/tenstorrent/$i/pids"
    exit 90
  fi
done

if docker ps -a --format '{{.Names}}' | grep -qx "$CNAME"; then
  if docker ps --format '{{.Names}}' | grep -qx "$CNAME"; then
    echo "ABORT: container $CNAME is already running."
    exit 91
  fi
  docker rm "$CNAME" >/dev/null
fi

CID=$(docker run -d --name "$CNAME" \
  -p "127.0.0.1:${PORT}:8000" \
  --device=/dev/tenstorrent:/dev/tenstorrent \
  --volume=/dev/hugepages-1G:/dev/hugepages-1G \
  --volume=/home/ttuser/work:/home/ttuser/work \
  --volume="${KCACHE_DIR}:/home/container_app_user/.cache/tt-metal-cache" \
  --ipc=host \
  -e ARCH_NAME=blackhole \
  -e TT_METAL_HOME=/home/container_app_user/tt-metal \
  -e PYTHONPATH="/home/container_app_user/tt-metal:/home/ttuser/work/nemochonk" \
  -e NEMOCHONK_MAX_SEQ_LEN="${NEMOCHONK_MAX_SEQ_LEN:-4096}" \
  -e NEMOCHONK_BFP8_CLASSES="${NEMOCHONK_BFP8_CLASSES:-}" \
  -e NEMOCHONK_REP_SHARED_BFP8="${NEMOCHONK_REP_SHARED_BFP8:-0}" \
  -e NEMOCHONK_Q4_WEIGHTS="${NEMOCHONK_Q4_WEIGHTS:-}" \
  --entrypoint "$PY" \
  "$IMAGE" \
  -m uvicorn server.app:app --host 0.0.0.0 --port 8000 --log-level info)

echo "Started $CNAME ($CID) bound to 127.0.0.1:${PORT}. Waiting for /health..."
for _ in $(seq 1 180); do
  if ! docker ps --format '{{.Names}}' | grep -qx "$CNAME"; then
    echo "ERROR: container $CNAME exited during startup:"
    docker logs --tail 40 "$CNAME"
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" | grep -q '"status":"ok"'; then
    echo "READY: $(curl -sf "http://127.0.0.1:${PORT}/health")"
    exit 0
  fi
  sleep 1
done
echo "TIMEOUT waiting for /health"
exit 2
