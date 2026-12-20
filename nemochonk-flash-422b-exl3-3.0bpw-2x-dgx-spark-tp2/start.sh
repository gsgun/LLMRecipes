#!/usr/bin/env bash
# NemoChonk-Flash-422B-A24B-Preview decides the worker/head split; run from systemd on BOTH ranks.
# Usage: RANK=0 ./start.sh   (head: binds TP_MASTER, OpenAI HTTP :8020)
#        RANK=1 ./start.sh   (worker: connects to TP_MASTER)
# Always start rank 0 FIRST so it binds TP_MASTER before rank 1 connects.
set -euo pipefail

RANK="${RANK:-0}"
WARPGRID_BIN="${WARPGRID_BIN:-/home/gsgun/warpgrid-0.10.2/warpgrid}"
MODEL_DIR="${MODEL_DIR:-/home/gsgun/models/nemochonk-flash-422b-exl3-3.0bpw}"
TP_MASTER="${TP_MASTER:-10.100.8.2:29500}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8020}"
MAX_SLOTS="${MAX_SLOTS:-4}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-263000}"
DRAFT_K="${DRAFT_K:-3}"
LOG_DIR="${LOG_DIR:-/home/gsgun/nemochonk-422b}"

# c1 link: enp1s0f1np1 / rocep1s0f1 @10.100.8.x  (+ second rail enP2p1s0f1np1 / roceP2p1s0f1 @10.100.9.x)
# GID index 3 = RoCE v2 IPv4 (show_gids); NCCL_SOCKET_IFNAME must be the link netdev so
# the NCCL bootstrap never touches the LAN.
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f1np1}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f1,roceP2p1s0f1}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"

ARGS=(
  --model "${MODEL_DIR}"
  --tp-size 2 --tp-rank "${RANK}" --tp-master "${TP_MASTER}"
  --max-slots "${MAX_SLOTS}" --max-seq-len "${MAX_SEQ_LEN}" --draft-k "${DRAFT_K}"
)
if [[ "${RANK}" == "0" ]]; then
  ARGS+=(--host "${HOST}" --port "${PORT}" --dashboard)
fi
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/rank${RANK}.log"
echo "[nemochonk] launching rank ${RANK}: ${ARGS[*]}" >> "${LOG}"
exec "${WARPGRID_BIN}" "${ARGS[@]}" >> "${LOG}" 2>&1
