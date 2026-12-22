# Shared settings for start.sh, stop.sh, and scripts/prepare.sh.
# A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`
#   2. scripts/local.sh (this machine's own overrides; sourced as bash), then ./.env
#   3. the defaults below
_cfg_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -f "$_cfg_root/scripts/local.sh" ]]; then
  declare -A _cfg_env=()
  while IFS= read -r _n; do _cfg_env[$_n]=${!_n}; done < <(compgen -e)
  source "$_cfg_root/scripts/local.sh"
  for _n in "${!_cfg_env[@]}"; do [[ "${!_n-}" == "${_cfg_env[$_n]}" ]] || export "$_n=${_cfg_env[$_n]}"; done
  unset _cfg_env
fi
if [[ -f "$_cfg_root/.env" ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < "$_cfg_root/.env"
fi
unset _n _line _key _value

# ---------------------------------------------------------------- model & drafter checkpoints
# DERISKED=0 (default): meta-models/Muse-Glimmer-1.5-30B-NVFP4 (~16.2 GiB, pure NVFP4)
# DERISKED=1: Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4 (~23.6 GiB, BF16 embed/head + FP8 attn + NVFP4 MLP)
DERISKED="${DERISKED:-0}"
case "$DERISKED" in
  0)
    MODEL_REPO="${MODEL_REPO:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
    MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Muse-Glimmer-1.5-30B-NVFP4}"
    ;;
  1)
    MODEL_REPO="${MODEL_REPO:-Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4}"
    MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Muse-Glimmer-1.5-30B-DERISKED-NVFP4}"
    ;;
  *)
    printf '[%s] ERROR: DERISKED must be 0 or 1 (got: %s)\n' "$(date +%H:%M:%S)" "$DERISKED" >&2
    exit 1
    ;;
esac
MODEL_NAME="${MODEL_NAME:-$(basename "$MODEL_DIR")}"

DRAFTER_REPO="${DRAFTER_REPO:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
DRAFTER_DIR="${DRAFTER_DIR:-$HOME/models/hf/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"

# ---------------------------------------------------------------- upstream TensorFold engine
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-7436b454110b83aca95f830a3383b5ad81c149c8}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
ZIG_MIRRORS="${ZIG_MIRRORS-https://zig.linus.dev/zig}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
SM="${SM:-121}"

image_hash() {
  ( cd "$_cfg_root" || exit 1
    cat zig/patches-upstream/*.patch 2>/dev/null
    cat zig/Dockerfile
    echo "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE sm-$SM"
  ) | sha256sum | cut -c1-12
}
TAG_BASE="${TAG_BASE:-muse-glimmer-1.5-gb10}"
IMAGE="${IMAGE:-tensorfold-muse-glimmer:${TAG_BASE}-$(image_hash)}"

# ---------------------------------------------------------------- runtime mode: auto | docker | native
# auto: uses the local TensorFold native binary when already built, otherwise runs in Docker (zig/Dockerfile).
RUNTIME="${RUNTIME:-auto}"
NATIVE_BIN="${NATIVE_BIN:-$_cfg_root/TensorFold/zig-out/native/bin/tensorfold-native}"
CONTAINER_NAME="${CONTAINER_NAME:-muse-glimmer-1.5-tf}"
SYSTEMD_UNIT="${SYSTEMD_UNIT:-muse-glimmer-tensorfold}"

resolve_runtime() {
  case "$RUNTIME" in
    docker|native) echo "$RUNTIME" ;;
    auto)
      if [[ -x "$NATIVE_BIN" ]]; then
        echo "native"
      else
        echo "docker"
      fi ;;
    *) die "RUNTIME must be auto, docker, or native (got: $RUNTIME)" ;;
  esac
}

# ---------------------------------------------------------------- serving & API
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
if [[ "$DERISKED" == 1 ]]; then
  SERVED_NAME="${SERVED_NAME:-Muse-Glimmer-1.5-DERISKED}"
else
  SERVED_NAME="${SERVED_NAME:-Muse-Glimmer-1.5}"
fi
ALIASES="${ALIASES:-}"
CONTEXT="${CONTEXT:-1048576}"
MAX_TOKENS="${MAX_TOKENS:-262144}"
PARALLEL="${PARALLEL:-8}"
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
DRAFTS="${DRAFTS:-1}"
VISION="${VISION:-1}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-65536}"
VISION_VIDEO_TOKENS="${VISION_VIDEO_TOKENS:-32768}"
VISION_MAX_IMAGE_BYTES="${VISION_MAX_IMAGE_BYTES:-67108864}"
VISION_URLS="${VISION_URLS:-0}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-$_cfg_root/scripts/chat_template.jinja}"

# Auth: API_KEY=0 (default) opens LAN access via TENSORFOLD_ALLOW_OPEN_LAN=1; set API_KEY=1 or TENSORFOLD_API_KEY to lock.
API_KEY="${API_KEY:-0}"
API_KEY_FILE="${API_KEY_FILE:-$HOME/.cache/muse-glimmer-tensorfold/api.key}"
API_KEY_IN_CONTAINER="/run/tensorfold/api.key"

# ---------------------------------------------------------------- GB10 engine tuning (defaults match v15 + FP8 KV)
TF_MEMPOOL_WARM_MIB="${TF_MEMPOOL_WARM_MIB:-14336}"
TF_MG_KV_FP8="${TF_MG_KV_FP8:-1}"
TF_MG_BUCKET_SNAP="${TF_MG_BUCKET_SNAP:-1}"
TF_QMMF_PDL="${TF_QMMF_PDL:-1}"
TF_MG_DF2_NODES="${TF_MG_DF2_NODES:-63}"
TF_MG_DF2_SHARED_CAP="${TF_MG_DF2_SHARED_CAP:-15}"
TF_MG_DF2_C4_CAP="${TF_MG_DF2_C4_CAP:-7}"
TF_MG_DF2_CHILDREN="${TF_MG_DF2_CHILDREN:-6}"
TF_MG_DF2_TAU="${TF_MG_DF2_TAU:-1.6}"
TF_MG_DF2_GPU_SELECT="${TF_MG_DF2_GPU_SELECT:-1}"
TF_SSE_PACE="${TF_SSE_PACE:-1}"
ENGINE_MALLOC_TUNING="${ENGINE_MALLOC_TUNING:-1}"
WSL_CUDA_LIB="${WSL_CUDA_LIB:-/usr/lib/wsl/lib}"
TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-}"
TENSORFOLD_CUDA_MEMORY_LIMIT_GB="${TENSORFOLD_CUDA_MEMORY_LIMIT_GB:-}"

# ---------------------------------------------------------------- host state, cache & logs
CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache/muse-glimmer-tensorfold}"
STATE_DIR="${STATE_DIR:-$CACHE_ROOT/state}"
LOG_DIR="${LOG_DIR:-$_cfg_root/logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/tensorfold.log}"
LOG_KEEP="${LOG_KEEP:-10}"
LOG_MAX_SIZE="${LOG_MAX_SIZE:-100m}"
LOG_MAX_FILE="${LOG_MAX_FILE:-3}"
PID_FILE="${PID_FILE:-$_cfg_root/run/tensorfold.pid}"
PREPARED_MARKER="${PREPARED_MARKER:-$STATE_DIR/prepared.state}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"

MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-25}"
MIN_AVAIL_WAIT_S="${MIN_AVAIL_WAIT_S:-60}"
STOP_TIMEOUT="${STOP_TIMEOUT:-30}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-300}"

# ---------------------------------------------------------------- shared helpers
log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '[%s] WARN: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '[%s] ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }

mem_available_gib() {
  awk '/^MemAvailable:/ { printf "%.2f", $2 / 1048576 }' /proc/meminfo
}

use_systemd_user() {
  command -v systemd-run >/dev/null 2>&1 || return 1
  local st
  st=$(systemctl --user is-system-running 2>/dev/null || true)
  [[ "$st" == running || "$st" == degraded ]]
}

prepared_state() {
  local rt
  rt=$(resolve_runtime)
  printf 'rt=%s img=%s derisked=%s vision=%s max_img=%s model=%s drafter=%s drafts=%s\n' \
    "$rt" "$IMAGE" "$DERISKED" "$VISION" "$VISION_MAX_IMAGES" "$MODEL_DIR" "$DRAFTER_DIR" "$DRAFTS" | sha256sum | cut -c1-16
}

muse_engine_env() {
  local -n _out=$1
  _out=(
    "TENSORFOLD_NO_LIVE=1"
    "TF_MEMPOOL_WARM_MIB=$TF_MEMPOOL_WARM_MIB"
    "TF_MG_KV_FP8=$TF_MG_KV_FP8"
    "TF_MG_BUCKET_SNAP=$TF_MG_BUCKET_SNAP"
    "TF_QMMF_PDL=$TF_QMMF_PDL"
    "TF_MG_DF2_NODES=$TF_MG_DF2_NODES"
    "TF_MG_DF2_SHARED_CAP=$TF_MG_DF2_SHARED_CAP"
    "TF_MG_DF2_C4_CAP=$TF_MG_DF2_C4_CAP"
    "TF_MG_DF2_CHILDREN=$TF_MG_DF2_CHILDREN"
    "TF_MG_DF2_TAU=$TF_MG_DF2_TAU"
    "TF_MG_DF2_GPU_SELECT=$TF_MG_DF2_GPU_SELECT"
    "TF_SSE_PACE=$TF_SSE_PACE"
  )
  # WSL-native: the CUDA driver lives in /usr/lib/wsl/lib (libcuda.so.1)
  [[ -z "${WSL_CUDA_LIB:-}" ]] || _out+=("LD_LIBRARY_PATH=$WSL_CUDA_LIB")
  if [[ "$ENGINE_MALLOC_TUNING" == 1 ]]; then
    _out+=(
      "MALLOC_ARENA_MAX=2"
      "MALLOC_MMAP_THRESHOLD_=131072"
      "MALLOC_TRIM_THRESHOLD_=131072"
    )
  fi
  [[ -z "$TENSORFOLD_MEMORY_RESERVE_GIB" ]] || _out+=("TENSORFOLD_MEMORY_RESERVE_GIB=$TENSORFOLD_MEMORY_RESERVE_GIB")
  [[ -z "$TENSORFOLD_CUDA_MEMORY_LIMIT_GB" ]] || _out+=("TENSORFOLD_CUDA_MEMORY_LIMIT_GB=$TENSORFOLD_CUDA_MEMORY_LIMIT_GB")
  if [[ "$VISION" == 1 ]]; then
    [[ -z "${TENSORFOLD_LIBWEBP:-}" ]] || _out+=("TENSORFOLD_LIBWEBP=$TENSORFOLD_LIBWEBP")
    [[ -z "${TENSORFOLD_LIBTURBOJPEG:-}" ]] || _out+=("TENSORFOLD_LIBTURBOJPEG=$TENSORFOLD_LIBTURBOJPEG")
  fi
  if [[ "$API_KEY" != 1 && -z "${TENSORFOLD_API_KEY:-}" ]]; then
    _out+=("TENSORFOLD_ALLOW_OPEN_LAN=1")
  fi
}

save_container_log() {
  local dest="$LOG_DIR/container-$(date +%Y%m%d-%H%M%S).log.gz"
  mkdir -p "$LOG_DIR"
  docker logs "$CONTAINER_NAME" 2>&1 | gzip -c > "$dest" || { rm -f "$dest"; return 1; }
  ls -1t "$LOG_DIR"/container-*.log.gz 2>/dev/null | tail -n +"$((LOG_KEEP + 1))" | xargs -r rm -f
  echo "$dest"
}

api_key_ensure() {
  mkdir -p "$(dirname "$API_KEY_FILE")"
  if [[ ! -s "$API_KEY_FILE" ]]; then
    umask 077
    python3 -c 'import secrets; print("sk-tf-" + secrets.token_hex(24))' > "$API_KEY_FILE"
    log "Generated API key at $API_KEY_FILE"
  fi
}

checkpoint_complete() {
  local dir=$1
  [[ -d "$dir" && -s "$dir/config.json" ]] || return 1
  if [[ -s "$dir/model.safetensors.index.json" ]]; then
    python3 -c '
import json, os, sys
d = sys.argv[1]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
shards = sorted(set((idx.get("weight_map") or {}).values()))
assert shards, "empty weight_map"
missing = [s for s in shards if not os.path.isfile(os.path.join(d, s)) or os.path.getsize(os.path.join(d, s)) == 0]
sys.exit(0 if not missing else 1)
' "$dir" 2>/dev/null
  else
    compgen -G "$dir/*.safetensors" >/dev/null
  fi
}

download_hf() {
  local repo=$1 dir=$2 label=$3
  if [[ "${AUTO_DOWNLOAD:-1}" != 1 ]]; then
    die "$label missing or incomplete at $dir
  Download it first:
    hf download $repo --local-dir $dir
  Or leave AUTO_DOWNLOAD=1 (default) / point the path in scripts/local.sh."
  fi
  mkdir -p "$dir" "$HF_CACHE/hub"
  log "Downloading $label ($repo) -> $dir"
  if command -v hf >/dev/null 2>&1; then
    HF_HOME="$HF_CACHE" hf download "$repo" --local-dir "$dir" \
      || die "failed to download $repo into $dir via hf"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_HOME="$HF_CACHE" huggingface-cli download "$repo" --local-dir "$dir" \
      || die "failed to download $repo into $dir via huggingface-cli"
  elif python3 -c 'import huggingface_hub' >/dev/null 2>&1; then
    HF_HOME="$HF_CACHE" python3 -c '
import os, sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], token=os.environ.get("HF_TOKEN") or None)
' "$repo" "$dir" || die "failed to download $repo into $dir via huggingface_hub"
  else
    command -v curl >/dev/null 2>&1 || die "curl is required to download $repo (or install huggingface_hub: pip install -U huggingface_hub)"
    log "hf CLI not found; using built-in resumable Hugging Face downloader (python3 + curl)"
    python3 - "$repo" "$dir" << 'PY' || die "failed to download $repo into $dir"
import json, os, subprocess, sys, urllib.parse, urllib.request

repo, dest = sys.argv[1], sys.argv[2]
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
headers = {"User-Agent": "muse-glimmer-dgx-spark/1.0"}
if token:
    headers["Authorization"] = f"Bearer {token}"

api_url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
req = urllib.request.Request(api_url, headers=headers)
with urllib.request.urlopen(req, timeout=60) as r:
    items = json.loads(r.read().decode())

files = [x for x in items if x.get("type") == "file"]
if not files:
    raise SystemExit(f"no files found in {repo}")

for idx, item in enumerate(files, 1):
    rel = item["path"]
    expected = int(item.get("size") or 0)
    out_path = os.path.join(dest, rel)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.isfile(out_path) and (expected == 0 or os.path.getsize(out_path) == expected):
        continue
    part_path = out_path + ".part"
    url = f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(rel, safe='/')}"
    size_mb = expected / (1024 * 1024)
    print(f"  [{idx}/{len(files)}] {rel} ({size_mb:.1f} MiB)", flush=True)
    cmd = ["curl", "-fL", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", part_path]
    if sys.stdout.isatty():
        cmd.append("--progress-bar")
    else:
        cmd.append("-sS")
    if token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    cmd.append(url)
    subprocess.run(cmd, check=True)
    got = os.path.getsize(part_path)
    if expected and got != expected:
        raise SystemExit(f"size mismatch for {rel}: expected {expected}, got {got}")
    os.replace(part_path, out_path)
PY
  fi
}

ensure_checkpoints() {
  local target_label="Muse-Glimmer-1.5-30B-NVFP4 target checkpoint (~16.2 GiB)"
  [[ "$DERISKED" != 1 ]] || target_label="Muse-Glimmer-1.5-30B-DERISKED-NVFP4 target checkpoint (~23.6 GiB)"
  if ! checkpoint_complete "$MODEL_DIR"; then
    download_hf "$MODEL_REPO" "$MODEL_DIR" "$target_label"
  fi
  checkpoint_complete "$MODEL_DIR" || die "MODEL_DIR $MODEL_DIR is incomplete"
  log "Target weights verified: $MODEL_DIR"

  if [[ "$DRAFTS" == 1 ]]; then
    if ! checkpoint_complete "$DRAFTER_DIR"; then
      download_hf "$DRAFTER_REPO" "$DRAFTER_DIR" "Muse-Glimmer-1.5 DFlash-2 drafter (~1.7 GiB)"
    fi
    checkpoint_complete "$DRAFTER_DIR" || die "DRAFTER_DIR $DRAFTER_DIR is incomplete"
    log "DFlash-2 drafter verified: $DRAFTER_DIR"
  fi
}