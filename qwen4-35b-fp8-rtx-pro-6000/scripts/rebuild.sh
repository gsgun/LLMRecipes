#!/usr/bin/env bash
# Build or incrementally rebuild the tensorfold:source Docker image from TensorFold/.
#
# Usage:
#   ./scripts/rebuild.sh                  # Full build on first run; fast incremental Zig rebuild thereafter
#   ./scripts/rebuild.sh --full           # Force a clean full Docker build from Dockerfile.source
#   ./scripts/rebuild.sh qmmf fp8_experts # Incrementally recompile specific .cu fatbins + Zig binary
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
cd "$ROOT_DIR"

t0=$(date +%s)
FORCE_FULL=0
if [[ "${1:-}" == "--full" ]]; then
  FORCE_FULL=1
  shift
fi

has_image() { docker image inspect "$1" >/dev/null 2>&1; }

if (( FORCE_FULL )) || ! has_image tensorfold:source || ! has_image tensorfold:builder || [[ ! -d "$ROOT_DIR/TensorFold/zig-out/fatbin" ]]; then
  echo "[rebuild] Running clean full Docker build of tensorfold:source from TensorFold/Dockerfile.source..."
  docker build -t tensorfold:source -f "$ROOT_DIR/TensorFold/Dockerfile.source" "$ROOT_DIR/TensorFold"
  t2=$(date +%s)
  echo "[rebuild] Built tensorfold:source in $((t2 - t0))s."
  exit 0
fi

if (( $# > 0 )); then
  for name in "$@"; do
    echo "[rebuild] Compiling CUDA kernel ${name}.cu -> zig-out/fatbin/${name}.fatbin..."
    docker run --rm --user "$(id -u):$(id -g)" \
      -v "$ROOT_DIR/TensorFold:/tensorfold" \
      -w /tensorfold \
      --entrypoint /usr/local/cuda/bin/nvcc \
      tensorfold:builder \
      --fatbin -O3 -gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_121,code=sm_121 -Izig/kernels/cuda \
      "zig/kernels/cuda/${name}.cu" -o "zig-out/fatbin/${name}.fatbin"
  done
fi

echo "[rebuild] Compiling tensorfold-native with prebuilt fatbins..."
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$ROOT_DIR/TensorFold:/tensorfold" \
  -w /tensorfold \
  -e ZIG_GLOBAL_CACHE_DIR=/tensorfold/.zig-global-cache \
  --entrypoint /opt/zig/zig \
  tensorfold:builder \
  build -Dfatbins=/tensorfold/zig-out/fatbin -Doptimize=fast --prefix /tensorfold/zig-out native

t1=$(date +%s)
echo "[rebuild] Compile finished in $((t1 - t0))s. Packaging tensorfold:source..."

docker build -q -t tensorfold:source -f - "$ROOT_DIR/TensorFold" <<'DOCKERFILE'
FROM tensorfold:source
USER root
COPY zig-out/native /opt/tensorfold/native
USER ubuntu
DOCKERFILE

t2=$(date +%s)
echo "[rebuild] Packaged tensorfold:source in $((t2 - t1))s (total $((t2 - t0))s)."
