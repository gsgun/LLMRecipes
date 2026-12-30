#!/usr/bin/env bash
# Size the --kv-pool for Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3.
#
# The pack is KV-agnostic: the pool is a RUNTIME serve flag, not a pack
# property. The 48 GB pack does not change when you change the pool — you
# only change --kv-pool at server start. This script prints the largest
# pool that fits the GPU's free VRAM after a conservative floor for the
# weights + FP4 decode cache (~16 GiB) and a 1.5 GiB serve reserve.
#
# Usage:  ./scripts/size-kv-pool.sh [gpu-index]
set -euo pipefail

GPU="${1:-0}"
RESERVE_MIB=1536
WEIGHTS_FLOOR_GIB=17           # engine places 16.3 GiB of weights; +margin
BYTES_PER_TOKEN=7168          # 7.0 KiB/token (conservative; measured 6.9 KiB)

if ! command -v nvidia-smi >/dev/null 2>&1; then
  cat <<'EOF'
nvidia-smi not available — manual sizing (FP8 KV pool, ~6.9 KiB/token):

  pool_tokens = (free_VRAM_GiB - 17 GiB weights floor - 1.5 GiB reserve)
                / 0.00695 GiB/token

Reference points:
  2,621,440 tokens -> 18.21 GiB  (production default, RTX PRO 6000 96 GiB)
  1,048,576 tokens ->  7.29 GiB  (fits a 24 GiB GPU with room to spare)
    524,288 tokens ->  3.65 GiB  (small-GPU / low-parallelism use)
    131,072 tokens ->  0.91 GiB  (single-stream / smoke-test use)

Then start with:  KV_POOL=<value> ./start.sh
EOF
  exit 0
fi

free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -1 || true)
if ! [[ "$free_mib" =~ ^[0-9]+$ ]]; then
  echo "could not read free VRAM for GPU $GPU (is the GPU busy / nvidia-smi blocked?)" >&2
  exit 1
fi

budget_mib=$(( free_mib - WEIGHTS_FLOOR_GIB * 1024 - RESERVE_MIB ))
if (( budget_mib <= 0 )); then
  echo "free VRAM (${free_mib} MiB) does not cover the ${WEIGHTS_FLOOR_GIB} GiB weights floor + ${RESERVE_MIB} MiB reserve."
  echo "This pack does not fit on this GPU at any pool size."
  exit 1
fi

max_tokens=$(( budget_mib * 1048576 / BYTES_PER_TOKEN ))
# round down to a power of two for a clean pool
rounded=1
while (( rounded * 2 <= max_tokens )); do rounded=$(( rounded * 2 )); done

echo "GPU $GPU free VRAM: ${free_mib} MiB"
echo "budget after ${WEIGHTS_FLOOR_GIB} GiB weights floor + ${RESERVE_MIB} MiB reserve: ${budget_mib} MiB"
echo ""
echo "recommended KV_POOL: $rounded  (tokens, ~$(( rounded * BYTES_PER_TOKEN / 1073741824 )) GiB of FP8 KV)"
echo ""
echo "to use:  KV_POOL=$rounded ./start.sh"
echo ""
echo "lower values for less parallel load: 2621440 (prod), 1048576, 524288, 131072"
