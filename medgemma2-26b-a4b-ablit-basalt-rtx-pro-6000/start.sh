#!/usr/bin/env bash
# MedGemma-2 26B A4B Abliterated — Basalt NVFP4 on RTX PRO 6000 (orion, WSL2)
# Env defaults (config.sh style): override via environment or .env
set -euo pipefail
PORT="${PORT:-8892}"
CONTEXT="${CONTEXT:-262144}"
PARALLEL="${PARALLEL:-6}"
PACK="${PACK:-drafter}"   # drafter | plain
HOST="${HOST:-0.0.0.0}"
B="${BASALT_DIR:-$HOME/basalt-v0.11.0/basalt-v0.11.0-linux-x64}"
case "$PACK" in
  drafter) MODEL="$HOME/models/basalt/MedGemma-2-26B-A4B-it-abliterated-drafter.basalt"; VISION="--vision dynamic" ;;
  plain)   MODEL="$HOME/models/basalt/MedGemma-2-26B-A4B-it-abliterated.basalt"; VISION="" ;;
  *) echo "PACK must be drafter or plain" >&2; exit 1 ;;
esac
exec "$B/bin/basalt" serve "$MODEL" --gpu 0 --kv fp8 \
  --max-context "$CONTEXT" --max-running "$PARALLEL" \
  $VISION --host "$HOST" --port "$PORT"
