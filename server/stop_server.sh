#!/usr/bin/env bash
set -euo pipefail

# Cleanly stop the NemoChonk-Nano-95B server via SIGTERM (never SIGKILL) and verify all 4 card pids are empty.
CNAME="${NEMOCHONK_CONTAINER_NAME:-nemochonk_openai_server}"

if ! docker ps --format '{{.Names}}' | grep -qx "$CNAME"; then
  echo "Container $CNAME is not running."
else
  echo "Sending SIGTERM to $CNAME..."
  docker kill --signal=SIGTERM "$CNAME" >/dev/null
  for _ in $(seq 1 60); do
    if ! docker ps --format '{{.Names}}' | grep -qx "$CNAME"; then
      break
    fi
    sleep 1
  done
  if docker ps --format '{{.Names}}' | grep -qx "$CNAME"; then
    echo "ERROR: $CNAME did not exit within 60s of SIGTERM. Leaving untouched!"
    exit 99
  fi
  docker rm "$CNAME" >/dev/null || true
fi

for i in 0 1 2 3; do
  if [ -s "/proc/driver/tenstorrent/$i/pids" ]; then
    echo "WARNING: /proc/driver/tenstorrent/$i/pids still non-empty:"
    cat "/proc/driver/tenstorrent/$i/pids"
    exit 98
  fi
done
echo "STOPPED cleanly; all 4 /proc/driver/tenstorrent/{0..3}/pids are empty."
