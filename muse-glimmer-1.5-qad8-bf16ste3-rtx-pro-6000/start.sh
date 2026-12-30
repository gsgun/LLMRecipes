#!/usr/bin/env bash
# Muse-Glimmer-1.5-30B DERISKED QAD8-BF16STE3 — Basalt fork on RTX PRO 6000 (orion, WSL2)
# Mirrors the production systemd user unit `basalt-muse-glimmer` (:8888).
# Env defaults; override via environment or .env.
set -euo pipefail

PORT="${PORT:-8888}"
CONTEXT="${CONTEXT:-393216}"          # served context (the pack holds 1048576)
PARALLEL="${PARALLEL:-12}"
KV_POOL="${KV_POOL:-2621440}"         # tokens; 18.2 GiB elastic FP8 KV (runtime-only flag)
RESERVE_MIB="${RESERVE_MIB:-1536}"
SPEC="${SPEC:-16}"                    # dflash draft window (batch-tapered in-engine)
HOST="${HOST:-0.0.0.0}"

# KV POOL IS A RUNTIME FLAG, NOT A PACK PROPERTY. The pack is KV-agnostic
# (1,048,576-token pack ctx). Changing the pool needs no new pack, no
# re-encode, no HF upload — just set KV_POOL at server start and restart:
#   KV_POOL=1048576 ./start.sh   (7.29 GiB)  |  KV_POOL=524288 (3.65 GiB)
#   KV_POOL=131072 (0.91 GiB) |  KV_POOL=2621440 (18.21 GiB, prod default)
# Size it to your GPU with: ./scripts/size-kv-pool.sh [gpu]

# The QAD8 hot-grid FP4 caches need the FORK binary, not the v0.11.0 release
# (the release engine lacks the qad8 pack path and fails at load).
FORK="${FORK_DIR:-$HOME/basalt-src-qad8}"
ENGINE="${ENGINE:-$FORK/bin/basalt}"
RUNTIME_VENV="${RUNTIME_VENV:-$HOME/basalt-v0.11.0/basalt-v0.11.0-linux-x64/.venv}"  # --python goes LAST
MODEL="${MODEL:-$HOME/models/basalt/Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3.basalt}"

# Batch-aware spec taper is compiled in and on by default (P0, e8ad414):
#   1-2 slots full 16-window, 3-7 capped at 6 drafts, >=8 one row a slot.
#   export BASALT_QAD8_SPEC_TAPER=0 to disable.
# MX8 env stays UNSET on this pack: hot-grid-only FP4, no BASALT_QAD8_MX8_TENSORS.

exec "$ENGINE" serve "$MODEL" \
  --gpu 0 --kv int8 \
  --max-context "$CONTEXT" --max-running "$PARALLEL" \
  --kv-pool "$KV_POOL" --vram-reserve-mib "$RESERVE_MIB" \
  --spec "$SPEC" --vision dynamic \
  --host "$HOST" --port "$PORT" \
  --python "$RUNTIME_VENV/bin/python3"
