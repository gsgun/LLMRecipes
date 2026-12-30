# Agent build notes — Qwen3.8-27B TP=2 on 2× DGX Spark

Machine contract distilled from `README.md` and the launcher scripts in this
directory. Production resident is `boot91` (deployed); `boot92` swap is pending
a clean A/B.

- **Nodes:** 2× NVIDIA DGX Spark (GB10, 128 GiB unified), direct 200 GbE
  ConnectX-7 RoCEv2 link, MTU 9000. Rank 0 = head (c1 / spark1), rank 1 = worker
  (spark2).
- **Engine:** TensorFold v0.6.0 + 8-bit TP=2 hybrid patch suite (see `patches/`).
  8-bit checkpoint (~15 GiB weights/rank under TP=2).
- **Launch:** per-node, positional — `./launch-tp2.sh` on rank 0 (head),
  `./launch-tp2.sh worker` on rank 1. `run_rank{0,1}.sh` + `tp2.env` carry the
  rank-specific docker flags and environment. Stop with `stop-tp2.sh`.
- **Geometry (hardcoded in `launch-tp2.sh`):** `--parallel 4 --context 262144`
  = 1,048,576 pooled tokens; FP8 KV 16 KiB/token/rank. Changing slots means
  editing the file on both ranks and relaunching — not env-overridable.
- **Memory:** `TENSORFOLD_MEMORY_RESERVE_GIB=24` symmetric (co-hosted decision
  stacks / llama-swap / OS / RoCE bounce buffers). `--prompt-cache-gib` is NOT
  passed (engine auto-sizes to min(16 GiB, RAM/8) per node).
- **Key env (`tp2.env`):** `NCCL_BUFFSIZE=33554432` (effective 8388608),
  `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `NCCL_PROTO=LL,LL128,Simple`,
  `TP2_DRAFT_GRAPH=1`, `TP2_PREFILL_FP8_GATHER=1`, `TP2_PREFILL_THRESH=512`.
- **CPU pinning:** both ranks `--cpuset-cpus 5-9,15-19` (Cortex-X925); unpinned
  dispatch migrates to 2.8 GHz A725 cores and stalls collective enqueueing.
- **No systemd unit** for the pair — launch is `stop-tp2.sh` + `nohup
  qwen38-tf-swap-up.sh`; no restart-on-boot.
- **Open issues (per README):** RoCE link degraded to 109.16 Gb/s of 200G with
  lane-0 PHY errors (pre-existing); v6-stride→v11 draft-module swap is the prime
  suspect for the ~2× decode regression (c1d 45.6 vs 85–89 tok/s) — clean v6/v6
  A/B pending before promoting boot91.

## Failure → fix

| Failure | Fix |
|---|---|
| Omitting `--no-prefill-fp8` silently keeps fp8 prefill (Qwen3.8 CUDA family default) | Pass `--no-prefill-fp8` explicitly |
| `NCCL_BLOCKING_WAIT=1` forces CPU sync on every collective | Removed; use `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` |
| Draft verification diverging across ranks (2549 enqueued / 2453 completed) | `DISABLE_DRAFTER=1` gate isolates Phase A (`--no-drafts`) |
| KV pool pin inactive at TP=2 (`engine.py:121` pins only when `tp==1`) | Do not rely on `TENSORFOLD_KV_POOL_GIB` at TP=2; KV grows on demand |
