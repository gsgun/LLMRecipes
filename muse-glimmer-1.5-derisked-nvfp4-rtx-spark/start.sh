#!/usr/bin/env bash
# Serve Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 on a single NVIDIA DGX Spark (GB10, sm_121) with upstream TensorFold:
#   - OpenAI & Anthropic-compatible API on http://<host>:PORT/v1 (default: 0.0.0.0:8888, keyless LAN)
# Usage: ./start.sh [restart|status|logs|help] [extra tensorfold-native serve args]
#   DRY_RUN=1 ./start.sh       # print launch command without starting anything
#   FOREGROUND=1 ./start.sh    # stay attached to server logs (for systemd)
#   PREPARE=0 ./start.sh       # skip automatic scripts/prepare.sh check
#   RUNTIME=docker ./start.sh  # force Docker container (zig/Dockerfile); auto uses local binary if built
#   DERISKED=1 ./start.sh      # use Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4 instead of default
#   VISION=0 ./start.sh        # disable vision tower (default: VISION=1, up to 50 images)
#   DRAFTS=0 ./start.sh        # serve base model without DFlash-2 speculative decoding
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

MODE=start
case "${1:-}" in
  start)   MODE=start; shift ;;
  restart) MODE=restart; shift ;;
  status)  MODE=status; shift ;;
  logs)    MODE=logs; shift ;;
  help|-h|--help) usage; exit 0 ;;
esac

RT=$(resolve_runtime)
API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
URL="http://$API_HOST:$PORT"

docker_running() { command -v docker >/dev/null 2>&1 && [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
docker_exists()  { command -v docker >/dev/null 2>&1 && docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; }
native_running() {
  if use_systemd_user && systemctl --user is-active --quiet "$SYSTEMD_UNIT" 2>/dev/null; then
    return 0
  fi
  [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null
}
server_running() {
  if [[ "$RT" == docker ]]; then docker_running; else native_running; fi
}

if [[ "$MODE" == status ]]; then
  if docker_running; then
    log "Docker container $CONTAINER_NAME: active"
  elif native_running; then
    if use_systemd_user && systemctl --user is-active --quiet "$SYSTEMD_UNIT" 2>/dev/null; then
      log "$SYSTEMD_UNIT (systemd --user, PID $(systemctl --user show -p MainPID --value "$SYSTEMD_UNIT")): active"
    else
      log "tensorfold-native (PID $(cat "$PID_FILE")): active"
    fi
  else
    log "Server: inactive"
  fi
  curl -fsS --max-time 3 "$URL/health" && echo "" || { log "Health: unreachable ($URL/health)"; exit 1; }
  exit 0
fi

if [[ "$MODE" == logs ]]; then
  if docker_exists; then
    exec docker logs -f "$CONTAINER_NAME"
  fi
  exec tail -n 100 -f "$LOG_FILE"
fi

DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1
[[ "$CONTEXT" =~ ^[1-9][0-9]*$ ]] || die "CONTEXT must be a positive integer, not $CONTEXT"
(( CONTEXT <= 1048576 )) || die "CONTEXT is at most 1048576, not $CONTEXT"
[[ -z "$MAX_TOKENS" || "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_TOKENS must be a positive integer, not $MAX_TOKENS"
[[ -z "$REASONING_EFFORT" || "$REASONING_EFFORT" =~ ^(low|medium|high|xhigh)$ ]] || die "REASONING_EFFORT must be low, medium, high or xhigh"

# Build serve arguments (paths differ between Docker container mounts and host native)
if [[ "$RT" == docker ]]; then
  MODEL_ARG="/model"
  DRAFTER_ARG="/drafter"
  KEY_ARG="$API_KEY_IN_CONTAINER"
  TEMPLATE_ARG="/run/tensorfold/chat_template.jinja"
  SERVE=(tensorfold-native serve "$MODEL_ARG")
else
  MODEL_ARG="$MODEL_DIR"
  DRAFTER_ARG="$DRAFTER_DIR"
  KEY_ARG="$API_KEY_FILE"
  TEMPLATE_ARG="$CHAT_TEMPLATE"
  SERVE=("$NATIVE_BIN" serve "$MODEL_ARG")
fi

[[ "$DRAFTS" != 1 ]] || SERVE+=(--drafter "$DRAFTER_ARG")
[[ -z "$CHAT_TEMPLATE" || ! -s "$CHAT_TEMPLATE" ]] || SERVE+=(--chat-template "$TEMPLATE_ARG")
SERVE+=(--host "$HOST" --port "$PORT" --context "$CONTEXT" --name "$SERVED_NAME")
[[ -z "$PARALLEL" ]] || SERVE+=(--parallel "$PARALLEL")
if [[ -n "$ALIASES" ]]; then
  IFS=',' read -ra _alias_arr <<< "$ALIASES"
  for _a in "${_alias_arr[@]}"; do
    _a="${_a#"${_a%%[![:space:]]*}"}"; _a="${_a%"${_a##*[![:space:]]*}"}"
    [[ -z "$_a" ]] || SERVE+=(--alias "$_a")
  done
fi
[[ -z "$MAX_TOKENS" ]] || SERVE+=(--max-tokens "$MAX_TOKENS")
[[ "$THINKING" != 0 ]] || SERVE+=(--no-thinking)
[[ "$DRAFTS" != 0 ]] || SERVE+=(--no-drafts)
if [[ "$VISION" == 1 ]]; then
  SERVE+=(--vision --vision-max-images "$VISION_MAX_IMAGES" --vision-image-tokens "$VISION_IMAGE_TOKENS" --vision-video-tokens "$VISION_VIDEO_TOKENS" --vision-max-image-bytes "$VISION_MAX_IMAGE_BYTES")
  [[ "$VISION_URLS" != 1 ]] || SERVE+=(--vision-urls)
fi
[[ -z "$REASONING_EFFORT" ]] || SERVE+=(--reasoning-effort "$REASONING_EFFORT")
if [[ -n "${TENSORFOLD_API_KEY:-}" ]]; then
  SERVE+=(--api-key "$TENSORFOLD_API_KEY")
elif [[ "$API_KEY" == 1 ]]; then
  SERVE+=(--api-key-file "$KEY_ARG")
fi
SERVE+=(--no-update-check "$@")

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
printf '\n%s  TensorFold (ashhart/TensorFold @ %s) · %s%s\n' "$M" "${TF_REF:0:8}" "$SERVED_NAME" "$R"
printf '%s  %s · 1 x DGX Spark (GB10 sm_%s) · %s ctx · %s%s%s · runtime %s · port %s%s\n\n' \
  "$D" "$MODEL_NAME" "$SM" "$CONTEXT" "$( [[ "$DERISKED" == 1 ]] && echo 'DERISKED-NVFP4' || echo 'NVFP4' )" "$( [[ "$VISION" == 1 ]] && echo " + Vision(${VISION_MAX_IMAGES})" || echo '' )" "$( [[ "$DRAFTS" == 1 ]] && echo ' + DFlash-2' || echo '' )" "$RT" "$PORT" "$R"

STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

mkdir -p "$STATE_DIR" "$LOG_DIR" "$(dirname "$PID_FILE")"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another start script is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing launch command; nothing is stopped, started or prepared"

stop_existing() {
  if docker_exists || native_running; then
    ./stop.sh
  fi
}

await_memory() {
  local waited=0
  while :; do
    HERE_GB=$(mem_available_gib)
    awk -v a="$HERE_GB" -v m="$MIN_AVAIL_GIB" 'BEGIN {exit !(a >= m)}' && return 0
    (( waited < MIN_AVAIL_WAIT_S )) || return 1
    sleep 2
    waited=$((waited + 2))
  done
}

if (( ! DRY )) && [[ "$MODE" == start ]] && server_running; then
  state=$(prepared_state) || die "cannot compute prepared_state"
  [[ "$state" == "$(cat "$PREPARED_MARKER" 2>/dev/null)" ]] || \
    die "requested configuration differs from running server; run ./start.sh restart"
  log "$SERVED_NAME is already running on this Spark (port $PORT, runtime=$RT). Use ./start.sh restart or ./stop.sh."
  exit 0
fi

# ---------------------------------------------------------------- 1. setup
step 1 "Setup: TensorFold engine ($RT), NVFP4 weights, and DFlash-2 drafter"
need_prepare=0
case "${PREPARE:-auto}" in
  1) need_prepare=1 ;;
  0) ;;
  *) state=$(prepared_state) || die "cannot compute prepared_state"
     [[ "$state" == "$(cat "$PREPARED_MARKER" 2>/dev/null)" ]] || need_prepare=1 ;;
esac
if [[ "$RT" == docker ]] && ! docker image inspect "$IMAGE" >/dev/null 2>&1; then need_prepare=1; fi
if [[ "$RT" == native ]] && [[ ! -x "$NATIVE_BIN" ]]; then need_prepare=1; fi
need_download=0
if ! checkpoint_complete "$MODEL_DIR"; then need_download=1; fi
if [[ "$DRAFTS" == 1 ]] && ! checkpoint_complete "$DRAFTER_DIR"; then need_download=1; fi
if (( need_download )) && [[ "${PREPARE:-auto}" != 0 ]]; then need_prepare=1; fi

if (( need_prepare )); then
  if (( DRY )); then
    log "DRY_RUN: scripts/prepare.sh would run now (runtime=$RT, download=$need_download)"
  else
    # Always stop running server before building/preparing to free unified RAM (~104 GiB)
    if docker_exists || native_running; then
      log "Stopping running server before preparation (frees unified RAM for build)"
      stop_existing
    fi
    ./scripts/prepare.sh
  fi
elif (( need_download )); then
  if (( DRY )); then
    log "DRY_RUN: would auto-download missing checkpoints ($MODEL_REPO$( [[ "$DRAFTS" == 1 ]] && echo " + $DRAFTER_REPO" || true ))"
  else
    ensure_checkpoints
  fi
else
  log "Ready: runtime=$RT, $MODEL_NAME$( [[ "$DRAFTS" == 1 ]] && echo " + $(basename "$DRAFTER_DIR")" || true )"
fi

# ---------------------------------------------------------------- 2. checks
step 2 "Checks: previous server, port $PORT, available memory"
if (( ! DRY )); then
  stop_existing
  if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
    die "port $PORT is already in use: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)"
  fi
  if (( MIN_AVAIL_GIB > 0 )); then
    await_memory || true
    if awk -v a="${HERE_GB:-0}" -v m="$MIN_AVAIL_GIB" 'BEGIN {exit !(a < m)}'; then
      die "only ${HERE_GB:-0} GiB memory available here, $MIN_AVAIL_GIB GiB needed (MIN_AVAIL_GIB=0 skips this check)"
    fi
    log "Available memory: ${HERE_GB} GiB"
  fi
fi

# ---------------------------------------------------------------- 3. launch
muse_engine_env ENGINE_ENV

AUTH=()
if [[ -n "${TENSORFOLD_API_KEY:-}" ]]; then
  AUTH=(-H "Authorization: Bearer ${TENSORFOLD_API_KEY}")
elif [[ "$API_KEY" == 1 ]]; then
  if (( DRY )); then
    log "DRY_RUN: API_KEY=1 would read $API_KEY_FILE"
  else
    api_key_ensure
    AUTH=(-H "Authorization: Bearer $(cat "$API_KEY_FILE")")
  fi
fi

if [[ "$RT" == docker ]]; then
  step 3 "Launch: Docker container $CONTAINER_NAME (port $PORT)"
  RUN_ARGS=(docker run -d --name "$CONTAINER_NAME" --init --gpus all --ipc=host --network host
            --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK)
  [[ -z "$LOG_MAX_SIZE" ]] || RUN_ARGS+=(--log-driver json-file --log-opt "max-size=$LOG_MAX_SIZE" --log-opt "max-file=$LOG_MAX_FILE")
  RUN_ARGS+=(-v "$MODEL_DIR:/model:ro")
  [[ "$DRAFTS" != 1 ]] || RUN_ARGS+=(-v "$DRAFTER_DIR:/drafter:ro")
  [[ -z "$CHAT_TEMPLATE" || ! -s "$CHAT_TEMPLATE" ]] || RUN_ARGS+=(-v "$CHAT_TEMPLATE:$TEMPLATE_ARG:ro")
  [[ "$API_KEY" != 1 ]] || RUN_ARGS+=(-v "$API_KEY_FILE:$API_KEY_IN_CONTAINER:ro")
  for x in "${ENGINE_ENV[@]}"; do RUN_ARGS+=(-e "$x"); done
  RUN_ARGS+=("$IMAGE" "${SERVE[@]}")

  if (( DRY )); then
    printf '[dry-run] docker launch:\n  %s\n' "$(printf '%q ' "${RUN_ARGS[@]}")"
    exit 0
  fi
  log "Launching container $CONTAINER_NAME: ${SERVE[*]}"
  "${RUN_ARGS[@]}" >/dev/null
  if [[ "${FOREGROUND:-0}" == 1 ]]; then
    trap './stop.sh; exit 130' INT TERM
    docker logs -f "$CONTAINER_NAME" || true
    exit "$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)"
  fi
else
  step 3 "Launch: native service $SYSTEMD_UNIT (port $PORT)"
  if (( DRY )); then
    printf '[dry-run] native launch (%s):\n  env %s %s\n' \
      "$(use_systemd_user && echo 'systemd --user' || echo 'setsid')" \
      "$(printf '%q ' "${ENGINE_ENV[@]}")" \
      "$(printf '%q ' "${SERVE[@]}")"
    exit 0
  fi
  : > "$LOG_FILE"
  if [[ "${FOREGROUND:-0}" == 1 ]]; then
    exec env "${ENGINE_ENV[@]}" "${SERVE[@]}"
  elif use_systemd_user; then
    ENV_FLAGS=()
    for x in "${ENGINE_ENV[@]}"; do ENV_FLAGS+=(--setenv="$x"); done
    systemd-run --user --unit="$SYSTEMD_UNIT" --collect \
      "${ENV_FLAGS[@]}" \
      --property="StandardOutput=file:${LOG_FILE}" \
      --property="StandardError=file:${LOG_FILE}" \
      "${SERVE[@]}" >/dev/null
    log "Started $SYSTEMD_UNIT (systemd --user, log: $LOG_FILE)"
  else
    env "${ENGINE_ENV[@]}" setsid "${SERVE[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
    echo "$!" > "$PID_FILE"
    log "Started tensorfold-native (PID $(cat "$PID_FILE"), log: $LOG_FILE)"
  fi
fi

# ---------------------------------------------------------------- 4. load
step 4 "Loading: NVFP4 target weights, DFlash-2 drafter, KV pool, and mempool pre-warm"
if [[ "$RT" == docker ]]; then
  docker logs -f "$CONTAINER_NAME" 2>&1 | sed -u "s/^/  ${D}│${R} /" &
else
  tail -n +1 -f "$LOG_FILE" 2>&1 | sed -u "s/^/  ${D}│${R} /" &
fi
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
fail() {
  kill $LOGS_PID 2>/dev/null || true
  die "$1"
}

start=$SECONDS
until curl -sf --max-time 3 "${AUTH[@]}" "$URL/v1/models" >/dev/null 2>&1; do
  if ! server_running; then
    fail "server exited before becoming ready (check logs)"
  fi
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s (WAIT_TIMEOUT)"
  sleep 1
done
kill $LOGS_PID 2>/dev/null || true
wait $LOGS_PID 2>/dev/null || true
trap - EXIT
log "Server answered after $((SECONDS - start))s"

# ---------------------------------------------------------------- 5. smoke test
step 5 "Smoke test: one chat completion"
if smoke=$(curl -s --max-time 120 "${AUTH[@]}" "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
             -d "{\"model\": \"$SERVED_NAME\", \"max_tokens\": 128, \"temperature\": 0, \"reasoning_effort\": \"low\", \"messages\": [{\"role\": \"user\", \"content\": \"What is 17 * 23? Reply with the number only.\"}]}" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); c = r["choices"][0]["message"].get("content") or ""; assert "391" in c, f"unexpected: {c!r}"; print(repr(c.strip()[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the server is still running"
fi

mem_here=$(mem_available_gib)
log "Memory after load: ${mem_here} GiB available"

IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s is now LIVE! on port %s%s\n\n' "$G" "$SERVED_NAME" "$PORT" "$R"
cat <<EOF
    API      http://${IP:-<spark-address>}:$PORT/v1   (model: $SERVED_NAME)
    Engine   ashhart/TensorFold @ ${TF_REF:0:12} (tensorfold-native, runtime=$RT, sm_$SM)
    Weights  $MODEL_DIR ($( [[ "$DERISKED" == 1 ]] && echo 'DERISKED-NVFP4: BF16 embed/head + FP8 attn + NVFP4 MLP' || echo 'NVFP4 MIXED_PRECISION' ))
    Vision   $( [[ "$VISION" == 1 ]] && echo "enabled (up to $VISION_MAX_IMAGES images, $VISION_IMAGE_TOKENS image tokens, $VISION_VIDEO_TOKENS video tokens)" || echo "disabled (VISION=0)" )
    Drafter  $( [[ "$DRAFTS" == 1 ]] && echo "$DRAFTER_DIR (W4A16_NVFP4 DFlash-2, 63-node coupled tree)" || echo "disabled (DRAFTS=0)" )
    Window   $CONTEXT tokens · up to ${PARALLEL:-auto} streams · mempool warm ${TF_MEMPOOL_WARM_MIB} MiB · auth $( [[ "$API_KEY" == 1 || -n "${TENSORFOLD_API_KEY:-}" ]] && echo "api-key" || echo "open-lan" )
    Logs     $( [[ "$RT" == docker ]] && echo "docker logs -f $CONTAINER_NAME" || echo "./start.sh logs  ($LOG_FILE)" )
    Status   ./start.sh status
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF
