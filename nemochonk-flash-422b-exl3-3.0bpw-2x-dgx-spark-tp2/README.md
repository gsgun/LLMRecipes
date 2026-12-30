# NemoChonk-Flash-422B-A24B-Preview EXL3 3.0 bpw — 2× DGX Spark (TP=2, warpgrid v0.10.2)
> **UNVERIFIED 2026-12-30** — deployment status uncertain, no live confirmation. See [`UNVERIFIED.md`](UNVERIFIED.md).


![NemoChonk-Flash-422B EXL3 on 2x DGX Spark](banner.webp)


Serving recipe for `Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw`
(155 GiB text backbone, 3.06 effective bpw, native MTP sidecar in the same
checkpoint: `model-mtp.safetensors`, `mtp=1` loaded) on **2× NVIDIA DGX Spark
(GB10, sm_121a), TP=2**, using **warpgrid v0.10.2**
(`linux-aarch64-sm121a-cuda13.0`), not TensorFold/vLLM/SGLang.

Why warpgrid: the checkpoint is **EXL3 (exllamav3 mul1)** — vLLM/SGLang do not
load EXL3, and TensorFold 1.4.7's `nemochonk` family has no EXL3 loader (CUDA
family = native MXFP4 experts + LBF11 dense only, no CUDA family entry for
`nemochonk` in `cuda_families.zig`). warpgrid v0.10.2 ships
`src/models/nemochonk/cuda/model.cu` with EXL3 mul1 + TP2 + Dual-Rail RDMA
AllReduce + native MTP (config.json `mtp` block → `cfg.mtp.enabled=true`,
`--draft-k 3` alone lights it up when the index includes `model-mtp.safetensors`).

## Measured on our c1 (2× DGX Spark, 2× 128 GB unified)

Sampler: **temp=0.0 greedy**, `--max-seq-len 263000 --max-slots 4 --draft-k 3`,
`reasoning_effort` untouched (default 0.9) unless noted. 1 request, 1 rep
(quick bring-up session — treat as single-pass estimates, not gated benches).

| Workload | Result |
|---|---:|
| Small-ctx decode (224 tok, c=1, MTP k=3, mean_a 3.39) | **44.1 tok/s** |
| Small-ctx TTFT, 24-tok prompt (c=1) | 0.22 s |
| Long-context single stream: 33,949-tok prompt, 1214 tok gen | **22.85 tok/s** |
| Tool call (get_weather, tools+`tool_choice:auto`, 40 tok) | **PASS** (`finish_reason=tool_calls`, args `{"city":"Tokyo"}`) |
| Load time | 127 s (rank0), 129 s (rank1) |
| VRAM / rank | 120.0 GB used, 1.2–1.8 GB free |
| Free host mem / rank after load | ~20 GB available |

Known gap: with **3–4 concurrent long-context slots (30–68K-tok prompts)**
decode drops to **0.3–2 tok/s** and prefill runs ~100–150 tok/s (vs ~900–1500
tok/s upstream at 16–20K single stream). Reported, not yet root-caused; the
upstream headline (29.9–30.3 tok/s at 19–20K, MTP k=3) was measured at c=1.
`spec=off` on concurrent requests is expected — upstream only runs the
single-slot speculative path when `active.size()==1 && slot_id==0`.

## Quickstart (c1: spark1 10.100.8.2 head, spark2 10.100.8.1 worker)

```bash
# both ranks, model dir identical on both (161 GiB):
hf download Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw \
  --local-dir ~/models/nemochonk-flash-422b-exl3-3.0bpw
# warpgrid v0.10.2 (CUDA 13.0 build — both Sparks are CUDA 13.0.3):
curl -LO https://github.com/cglab-public/warpgrid/releases/download/v0.10.2/warpgrid-v0.10.2-linux-aarch64-sm121a-cuda13.0.tar.gz
mkdir -p ~/warpgrid-0.10.2 && tar xzf warpgrid-v0.10.2-linux-aarch64-sm121a-cuda13.0.tar.gz -C ~/warpgrid-0.10.2
# then the systemd user units (see AGENT-BUILD-NOTES.md) or:
# rank 0 first, then rank 1 (start.sh is the ExecStart):
RANK=0 ./start.sh   # spark1   -> :8020
RANK=1 ./start.sh   # spark2
```

Smoke:
```bash
curl -s http://127.0.0.1:8020/health          # {"status":"ok","version":"v0.10.2"}
curl -s http://127.0.0.1:8020/v1/models       # id: NemoChonk
```

## Launch notes that bit us

- **Never launch the process from an SSH session.** The Sparks run a
  `session-reap.timer` (10 min) that SIGTERMs processes left in a closing
  logind session scope (killed the warpgrid worker mid-serve: `peer control
  socket EOF` on rank0, `/health` 503). Use the systemd **user** unit
  `nemochonk-tp2.service` (Restart=on-failure, kill only via systemctl).
- `liburing2` must be installed (`sudo apt-get install -y liburing2`) —
  the warpgrid binary links `liburing.so.2`.
- `--dflash2` is NOT needed: Mia's `model.safetensors.index.json` includes
  `model-mtp.safetensors`, so `--draft-k 3` enables MTP from the main
  checkpoint. Pointing `--dflash2` at the model dir would be treated as a
  DFlash2 dir path (must be a dir with `is_dflash2_dir`) — omit it.
- Request `model` is not validated: any name works, response echoes `NemoChonk`.
- Reasoning: `reasoning_effort` request field (`none|minimal|low|medium|high|xhigh|max`
  or a number) → the tekken template's `Thinking effort level: X` system
  message; `chat_template_kwargs: {enable_thinking: false}` maps to 0.
  Reasoning is always emitted in `reasoning_content`; small `max_tokens`
  without a budget returns empty `content` (`warn: truncated_in_reasoning`).
- `--dashboard` serves `/dashboard` on :8020; `/status` (JSON) and `/metrics`
  (Prometheus) are available unauthenticated.

## Credits & license

- Model: `Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw`
  (rev `049e2ade35e2faf982ccf68a7064fb4fa31823e9`), quantized from
  `mistralai/NemoChonk-Flash-422B-A24B-Preview` (rev `5941d164`).
- Engine: [cglab-public/warpgrid](https://github.com/cglab-public/warpgrid) v0.10.2
  (EXL3 mul1 CUDA sm_121a TP=2, Dual-Rail RDMA, native MTP sidecar).
- License: **Mistral 5 Ecosystem Open-Weight License** (see `LICENSE.md` in the
  model repo) — attribution `2026 - Mistral`.
- Recipe by GSGun, 2026-12-19.
