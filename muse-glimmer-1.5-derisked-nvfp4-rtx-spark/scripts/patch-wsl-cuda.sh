#!/usr/bin/env bash
# patch-wsl-cuda.sh — inject LD_LIBRARY_PATH=/usr/lib/wsl/lib into muse_engine_env
# so the native TF binary can reach the WSL CUDA driver (libcuda.so.1).
set -euo pipefail
CFG=/root/glimmer-build/scripts/config.sh
if grep -q 'WSL_CUDA_LIB' "$CFG"; then
  echo "already patched"
  exit 0
fi
python3 - "$CFG" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
# Insert LD_LIBRARY_PATH addition right after the _out=( array opens
needle = '  if [[ "$ENGINE_MALLOC_TUNING" == 1 ]]; then'
inject = '''  # WSL-native: the CUDA driver lives in /usr/lib/wsl/lib (libcuda.so.1)
  [[ -z "${WSL_CUDA_LIB:-}" ]] || _out+=("LD_LIBRARY_PATH=$WSL_CUDA_LIB")
  if [[ "$ENGINE_MALLOC_TUNING" == 1 ]]; then'''
if needle not in s:
    print("NEEDLE NOT FOUND", file=sys.stderr); sys.exit(1)
s = s.replace(needle, inject, 1)
# Add default WSL_CUDA_LIB var near ENGINE_MALLOC_TUNING
s = s.replace('ENGINE_MALLOC_TUNING="${ENGINE_MALLOC_TUNING:-1}"',
              'ENGINE_MALLOC_TUNING="${ENGINE_MALLOC_TUNING:-1}"\nWSL_CUDA_LIB="${WSL_CUDA_LIB:-/usr/lib/wsl/lib}"', 1)
open(p,'w').write(s)
print("PATCHED")
PY
grep -n 'WSL_CUDA_LIB' "$CFG" | head -5