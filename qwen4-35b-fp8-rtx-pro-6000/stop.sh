#!/usr/bin/env bash
# Stop and remove the TensorFold container.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

if ! docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "No container named $CONTAINER_NAME: nothing to stop"
  exit 0
fi
if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME")" == true ]]; then
  log "Stopping $CONTAINER_NAME (up to ${STOP_TIMEOUT:-30}s)"
  docker stop -t "${STOP_TIMEOUT:-30}" "$CONTAINER_NAME" >/dev/null
fi
docker rm -f "$CONTAINER_NAME" >/dev/null
log "Stopped and removed $CONTAINER_NAME"
