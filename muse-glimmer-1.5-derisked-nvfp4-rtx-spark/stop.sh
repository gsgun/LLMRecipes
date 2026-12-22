#!/usr/bin/env bash
# Stop the Muse-Glimmer-1.5 TensorFold server started by ./start.sh (Docker container and/or native
# systemd --user / PID process) and free its GPU memory on this DGX Spark.
# Requests still running are cut off after STOP_TIMEOUT seconds (default 30); active connections are
# reported before stopping. Docker logs are archived (gzipped) to LOG_DIR with LOG_KEEP retention.
# Usage: ./stop.sh      Env: CONTAINER_NAME, SYSTEMD_UNIT, PORT, STOP_TIMEOUT, LOG_DIR, LOG_KEEP
#   DRY_RUN=1 ./stop.sh   says what it would stop, and stops nothing
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
case "${1:-}" in
  help|-h|--help) usage; exit 0 ;;
esac

has_docker=0
if command -v docker >/dev/null 2>&1 && docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  has_docker=1
fi

has_systemd=0
if use_systemd_user && systemctl --user is-active --quiet "$SYSTEMD_UNIT" 2>/dev/null; then
  has_systemd=1
fi

has_pid=0
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  has_pid=1
fi

if (( has_docker == 0 && has_systemd == 0 && has_pid == 0 )); then
  rm -f "$PID_FILE" 2>/dev/null || true
  log "No running Muse-Glimmer-1.5 server ($CONTAINER_NAME / $SYSTEMD_UNIT): nothing to stop"
  exit 0
fi

# Check active requests before stopping
api_host="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && api_host=127.0.0.1
busy=$(curl -s --max-time 3 "http://$api_host:$PORT/health" 2>/dev/null |
       python3 -c 'import json,sys; d = json.load(sys.stdin); print((d.get("live") or {}).get("connections", 0))' 2>/dev/null || echo 0)
(( busy == 0 )) || warn "$busy request(s) still running will be cut off"

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  log "DRY_RUN=1: nothing is stopped"
  (( has_docker == 0 ))  || printf '[dry-run] docker stop -t %s %s; (log saved to %s); docker rm -f %s\n' "$STOP_TIMEOUT" "$CONTAINER_NAME" "$LOG_DIR" "$CONTAINER_NAME"
  (( has_systemd == 0 )) || printf '[dry-run] systemctl --user stop %s\n' "$SYSTEMD_UNIT"
  (( has_pid == 0 ))     || printf '[dry-run] kill PID %s (%s)\n' "$(cat "$PID_FILE")" "$PID_FILE"
  exit 0
fi

if (( has_docker )); then
  log "Stopping Docker container $CONTAINER_NAME (up to ${STOP_TIMEOUT}s)"
  docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null 2>&1 || true
  saved=$(save_container_log) || warn "could not archive container log to $LOG_DIR"
  docker rm -f "$CONTAINER_NAME" >/dev/null
  log "Stopped and removed $CONTAINER_NAME${saved:+; its log: $saved}"
fi

if (( has_systemd )); then
  log "Stopping systemd --user unit $SYSTEMD_UNIT"
  systemctl --user stop "$SYSTEMD_UNIT" 2>/dev/null || true
  systemctl --user reset-failed "$SYSTEMD_UNIT" 2>/dev/null || true
  log "Stopped $SYSTEMD_UNIT (log: $LOG_FILE)"
fi

if (( has_pid )); then
  pid=$(cat "$PID_FILE")
  log "Stopping tensorfold-native (PID $pid)"
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 "$((STOP_TIMEOUT * 4))"); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.25
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
  log "Stopped PID $pid"
fi

log "Stopped Muse-Glimmer-1.5 server; GPU memory is free again ($(mem_available_gib) GiB available)"
