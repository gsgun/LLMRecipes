# AGENT-BUILD-NOTES — NemoChonk-Flash-422B EXL3 3.0bpw on 2× DGX Spark TP2

## Machine contract
- Nodes: c1 = spark1 (192.168.8.139, link 10.100.8.2) rank0/head; spark2 (192.168.8.150, link 10.100.8.1) rank1/worker.
- Arch: GB10 aarch64, sm_121a, CUDA 13.0.3 (driver 580.178.04/580.196.07), NCCL 2.30.7, libibverbs present. **CUDA 13.0 build of warpgrid** (not 13.5).
- Model: `~/models/nemochonk-flash-422b-exl3-3.0bpw` on BOTH ranks (same path, 161 GiB: 36 shards + model-mtp.safetensors + index incl. mtp + config.json w/ `mtp` block + quantization_config.json 49.8 MB + tekken.json/tokenizer).
  HF repo `Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw` rev `049e2ade35e2faf982ccf68a7064fb4fa31823e9`.
- Engine: `~/warpgrid-0.10.2/warpgrid` (release `v0.10.2`, asset `warpgrid-v0.10.2-linux-aarch64-sm121a-cuda13.0.tar.gz`, sha256 `fbe105d31331b73339c0ce0fcf101a230086b0509487218b091af2dad4bbb007`). Requires `liburing2`.
- Link: `NCCL_SOCKET_IFNAME=enp1s0f1np1` `NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1` `NCCL_IB_GID_INDEX=3` (RoCE v2 IPv4; verify `show_gids`).
- TP: `--tp-size 2 --tp-rank {0,1} --tp-master 10.100.8.2:29500` (rank0 listens, rank1 connects — **start rank0 first**).
- Flags: `--max-slots 4 --max-seq-len 263000 --draft-k 3` ; rank0 `--host 0.0.0.0 --port 8020 --dashboard`.
- Service: systemd **user** unit `nemochonk-tp2.service` on both ranks (Type=simple, Environment=HOME=/home/gsgun RANK=0|1, ExecStart=~/nemochonk-422b/start.sh, Restart=on-failure, RestartSec=10, TimeoutStartSec=1800). Linger=yes on both. `loginctl` irrelevant after unit — do NOT launch from ssh session (session-reap.timer kills it).
- Logs: `~/nemochonk-422b/rank0.log` / `rank1.log`.

## Gates / fail modes hit
- `liburing.so.2: cannot open shared object file` → `sudo -n apt-get install -y liburing2` (both ranks).
- Worker killed → rank0 logs `[warpgrid-rdma] peer control socket EOF; aborting RDMA` then `FATAL worker exception ... /health unhealthy 503`; rank0 stays alive → restart both units (`systemctl --user restart nemochonk-tp2.service` on rank0 then rank1).
- `warn: truncated_in_reasoning ... content empty` → max_tokens too small for the thinking budget; raise max_tokens or set reasoning_effort low/none.
- No `--api-key` (auth=OFF) — matches the fleet's c1 :8020 contract (LiteLLM leg uses api_key tensorfold-local, ignored by server).
- vLLM/SGLang cannot load EXL3; TF 1.4.7 has no EXL3 loader for nemochonk. Do not re-try them and expect EXL3 weights to load.

## Bench protocol
`curl :8020/v1/chat/completions` with `model:"NemoChonk"`, temp=0 greedies, small prompt, max_tokens=100..300 → read `[warpgrid] req slot=... tps=... spec=dspark(mean_a=...)` in rank0.log (server-side decode tps), or `/status` (`latency.decode_tok_per_sec`). Named sampler = temp 0, top_p default 1.0, min_p 0.0 (warpgrid defaults; its log says default_temp=0.00).
MTP: `spec=dspark(mean_a=x)`; speculative only for single-active-slot `slot_id==0` path in server.hpp — concurrent requests log `spec=off`.

## Verification (promotion)
- /health 200; /v1/models → id `NemoChonk`; greedy chat → content; tool call → finish_reason=tool_calls.
- LiteLLM leg check: chat via :4000 `model=glm-5.3-flash-c1` → response header `x-litellm-model-api-base: http://192.168.8.139:8020/v1`.
- Fleet: snapshot node resident = NemoChonk; fleet_topology 53/53 live legs; governor `_open_breaker_hosts({})` == set().

## Rollback
- `systemctl --user stop nemochonk-tp2.service` on both ranks; `systemctl --user start glm53-1104.service` (was disabled; container glm53-spark is stopped not removed: `docker start glm53-spark` on spark2 then spark1); re-enable c1-glm-watchdog.timer (user+system), c1-wedge-watchdog.service; restore LiteLLM `model: openai/GLM-5.3-Flash-EXL3` and max_input_tokens 447000 from `*.bak-1219-nemochonk`; restart litellm-proxy/fleet-dash/vela3-decision.
