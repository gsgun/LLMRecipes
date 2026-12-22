#!/usr/bin/env bash
# Prepare a single NVIDIA DGX Spark (GB10, sm_121) to serve Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 with TensorFold:
#   1. Preflight checks (GPU, Docker or native Zig/CUDA toolchain)
#   2. Engine build: Docker image (zig/Dockerfile) for RUNTIME=docker, or local native binary for RUNTIME=native
#   3. Target NVFP4 checkpoint at MODEL_DIR verified (auto-downloaded from MODEL_REPO if missing unless AUTO_DOWNLOAD=0)
#   4. DFlash-2 drafter at DRAFTER_DIR verified when DRAFTS=1 (auto-downloaded from DRAFTER_REPO if missing)
#   5. Prepared marker written
# Safe to re-run: finished steps are skipped. Pass --rebuild to force rebuilding the engine.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

REBUILD=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

RT=$(resolve_runtime)
mkdir -p "$STATE_DIR" "$CACHE_ROOT" "$LOG_DIR" "$HF_CACHE/hub"
exec 9>"$STATE_DIR/prepare.lock"
flock -n 9 || die "another scripts/prepare.sh is already running; wait for it or stop it"

# ---------------------------------------------------------------- 1. preflight
log "Preflight checks on this Spark (runtime=$RT, sm_$SM)"
nvidia-smi -L >/dev/null 2>&1 || warn "nvidia-smi failed: check the NVIDIA driver"
if [[ "$RT" == docker ]]; then
  command -v docker >/dev/null || die "docker is not installed (or set RUNTIME=native)"
  docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
fi

# ---------------------------------------------------------------- 2. engine build
if [[ "$RT" == docker ]]; then
  hash=$(image_hash)
  built=$(docker image inspect -f '{{index .Config.Labels "tf.hash"}}' "$IMAGE" 2>/dev/null || true)
  if [[ $REBUILD -eq 1 || "$built" != "$hash" ]]; then
    docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 || { log "Pulling $BASE_IMAGE"; docker pull "$BASE_IMAGE" >/dev/null; }
    log "Building $IMAGE from $TF_REPO @ ${TF_REF:0:12} (Zig $ZIG_VERSION, sm_$SM)"
    ctx=$(mktemp -d "$STATE_DIR/build.XXXXXX")
    trap 'rm -rf -- "$ctx"' EXIT
    cp zig/Dockerfile "$ctx/Dockerfile"
    mkdir -p "$ctx/patches-upstream"
    cp -r zig/patches-upstream/. "$ctx/patches-upstream/" 2>/dev/null || true
    nocache=(); [[ $REBUILD -eq 1 ]] && nocache=(--no-cache)
    docker build "${nocache[@]}" -t "$IMAGE" -f "$ctx/Dockerfile" \
      --build-arg BASE_IMAGE="$BASE_IMAGE" \
      --build-arg SM="$SM" \
      --build-arg TF_REPO="$TF_REPO" \
      --build-arg TF_REF="$TF_REF" \
      --build-arg ZIG_VERSION="$ZIG_VERSION" \
      --build-arg ZIG_SHA256="$ZIG_SHA256" \
      --build-arg ZIG_MIRRORS="$ZIG_MIRRORS" \
      --build-arg IMAGE_HASH="$hash" \
      "$ctx"
    rm -rf -- "$ctx"; trap - EXIT
  else
    log "Image $IMAGE already built (hash $hash; --rebuild forces it)"
  fi
else
  if [[ $REBUILD -eq 1 || ! -x "$NATIVE_BIN" ]]; then
    if [[ ! -d "$PWD/TensorFold/.git" ]]; then
      log "Cloning $TF_REPO @ ${TF_REF:0:12} into TensorFold/"
      git init -q "$PWD/TensorFold"
      git -C "$PWD/TensorFold" remote add origin "$TF_REPO"
      git -C "$PWD/TensorFold" fetch -q --depth 1 origin "$TF_REF"
      git -C "$PWD/TensorFold" checkout -q --detach FETCH_HEAD
      for p in "$PWD"/zig/patches-upstream/*.patch; do
        [[ -e "$p" ]] || continue
        log "Applying $(basename "$p")"
        git -C "$PWD/TensorFold" apply --check "$p" && git -C "$PWD/TensorFold" apply "$p"
      done
    fi
    log "Building native TensorFold binary (sm_$SM, ReleaseFast)"
    (
      cd "$PWD/TensorFold"
      PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH" \
        zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm="$SM" -Doptimize=fast
    )
    [[ -x "$NATIVE_BIN" ]] || die "native build did not produce $NATIVE_BIN"
  else
    log "Native binary ready: $NATIVE_BIN (--rebuild forces rebuild)"
  fi
fi

# ---------------------------------------------------------------- 3-4. target weights & DFlash-2 drafter
ensure_checkpoints

# ---------------------------------------------------------------- 5. marker
prepared_state > "$PREPARED_MARKER"
log "Prepared state recorded ($PREPARED_MARKER)"
