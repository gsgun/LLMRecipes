<h1 align="center">Qwen4-35B-A3B FP8 for DGX Spark (Looped opt-in)</h1>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br>
  <sub><b>Recipe v1.1</b> · 2026-12-06</sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <br><br>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <a href="#key-optimizations"><img src="https://img.shields.io/badge/CUDA-13.0_%7C_DGX_Spark_(sm__121)-76B900.svg" alt="CUDA 13.0 DGX Spark sm_121" /></a>
  <a href="#performance"><img src="https://img.shields.io/badge/Context-512K_Default_%7C_1M_Max_(FP8_KV)-orange.svg" alt="Context 512K Default | 1M Max" /></a>
</p>

<p align="center">
  <img src=".github/banner.webp" alt="Qwen4-35B-A3B FP8 for DGX Spark" width="100%" />
</p>

> **Port notice (gsgun/LLMRecipes):** this is MiaAI-Lab's DGX Spark recipe (`Qwen4-35B-FP8-DGX-Spark`, Apache-2.0) ported to **NVIDIA RTX PRO 6000 Blackwell, `sm_120`** and deployed on a Windows 11 / WSL2 host (Docker Desktop). Port changes: native-arch Zig download in `TensorFold/Dockerfile.source`, `TensorFold/Dockerfile.sm120` overlay installing the `-Dgpu=sm_120` binary over the shipped `sm_121` one, and a named-volume model layout for hosts with broken Docker bind mounts. Measured on RTX PRO 6000 96 GB at 262K ctx / 7 streams (no loop): **177.6 tok/s prose, 280.3 code, 576.1 agg @ x8**, vs 42.2 / 152.1 / 411.7 for a SGLang NVFP4 baseline on the same GPU. Everything below is upstream's documentation for the original `sm_121` target.

High-performance local serving, custom Blackwell CUDA kernels, DFlash2 speculative drafting, opt-in Looped recurrent depth, reproducible benchmarks, and quality verification for **`Qwen/Qwen4-35B-A3B-FP8`** (plus opt-in BF16 and `Blackfrost-AI/Cyber-Frost-35B-FP8`) on **NVIDIA DGX Spark (GB10, `sm_121`)** using **TensorFold (`flashnext`)**.

---

## Highlights

- **DFlash2 Speculative Drafting (Default)**: Ships with `RadixArk/Qwen4-35B-A3B-Dflash2` enabled by default (`DFLASH=1`) for faster single-stream/low-concurrency decode, faster 8K–256K prefill, and ~530 MiB less draft KV per stream (or `DFLASH=0` for built-in MTP). Auto-detects bundled `dflash2/` drafters (e.g. `Cyber-Frost-35B-FP8/dflash2`).
- **512K Default Context (1M Max Supported), 16 Concurrent Streams & ~3.89M Total KV Tokens**: Defaults to `524,288` (512K) context with `PARALLEL=16` concurrent streams in FP8 KV (`14.82 KiB/token`) — **3,893,248 tokens (~3.89M)** total KV capacity across **55.43 GiB** on a 128 GB DGX Spark (`524,288` contiguous tokens / `7.80 GiB` on stream 0 + `13,160 × 256`-token shared pages = `3,368,960` tokens / `47.63 GiB` across streams 1–15), with up to **`1,048,576` (1M) max context** supported (`CONTEXT=1048576`).
- **Custom Blackwell Kernels (`sm_121`)**: Fine-grained `1×64` `FP8G` quantization, pre-quantized W8A8 prompt GEMMs, `BM=128` MoE prefill, 2-CTA Cluster Split-K Hyper-Connections, single-kernel chunked WY Tensor-Core GDN prefill, and hardened 128K–1M QSA sparse attention.
- **Multimodal & Zero-VRAM Engram**: `--vision` enabled (up to 50 images) with SSD-backed Engram/PLE (`0 B` VRAM).
- **Opt-In Looped Recurrent Depth**: Built-in support for `Looped-Qwen4-35B-A3B` (`LOOP_PASSES=2|3`, `~23 MB` sidecar, zero duplicate base weights).
- **Verified Quality**: **7/7** executable core suite, **100%** needle recall from 4K to 127K, **11/11** Zig host test suites passing, and **0 B** stack spills across PTXAS audits.

---

## Performance — measured on this build's target (RTX PRO 6000 Blackwell, `sm_120`)

Measured on **1× NVIDIA RTX PRO 6000 Blackwell Workstation (96 GB, `sm_120`)** — `Cyber-Frost-35B-FP8`, 262,144-token context, FP8 KV cache, `parallel=7`, built-in MTP drafter (59.7% acceptance, 2.36 tok/round), `temperature=0`, thinking off, **median of 3 runs per cell, warmup discarded**. Decode cells are steady-state (warm prefix cache); treat them as best-case single-node numbers.

The upstream tables below (DGX Spark `sm_121`, 512K context, 16 streams, DFlash2, `temp=0.7`) are retained for reference — the two setups differ in GPU, precision path, drafter and sampling, so numbers are **not** comparable head-to-head.

### Decode Throughput — Prose

| Concurrency | Aggregate | Per stream | TTFT (median) |
|---|---:|---:|---:|
| **×1** | **274.3 tok/s** | 282.2 tok/s | 29 ms |
| **×2** | 266.8 tok/s | 135.8 tok/s | 41 ms |
| **×4** | **517.6 tok/s** | 132.5 tok/s | 59 ms |
| **×8** | **656.3 tok/s** | 123.8 tok/s | 109 ms |
| **×16**† | 655.7 tok/s | 122.4 tok/s | 2187 ms |

### Decode Throughput — Code

| Concurrency | Aggregate | Per stream | TTFT (median) |
|---|---:|---:|---:|
| **×1** | **317.7 tok/s** | 324.4 tok/s | 19 ms |
| **×2** | 320.9 tok/s | 163.8 tok/s | 38 ms |
| **×4** | **577.7 tok/s** | 149.7 tok/s | 60 ms |
| **×8** | **753.6 tok/s** | 144.5 tok/s | 134 ms |
| **×16**† | 738.6 tok/s | 144.5 tok/s | 1819 ms |

<sub>†`parallel=7` is the engine's own memory-sizing verdict at 262K context on 96 GB (`--parallel 8 needs 54.24 GiB, budget leaves 51.79 GiB`); ×16 oversubscribes the 7 stream slots, hence the flat aggregate and the TTFT step.</sub>

### Prefill Throughput

| Context | Prompt tokens | Prefill tok/s | TTFT | Needle recall |
|---|---:|---:|---:|---|
| **4K** | 4,345 | **13,041 tok/s** | 333 ms | PASS |
| **16K** | 18,536 | **20,960 tok/s** | 884 ms | PASS |
| **32K** | ~32,768 | ~42,300 tok/s | 774 ms | — |
| **64K** | ~65,536 | ~41,900 tok/s | 1564 ms | — |
| **128K** | ~131,072 | ~56,200 tok/s | 2331 ms | — |

<sub>4K/16K are dedicated bench runs with needle-recall gates; 32K–128K are single-pass estimates (high run-to-run variance from prefix-cache state) — treat as order-of-magnitude.</sub>

### Head-to-head, same GPU (A/B, this repo's `MEASURED/`)

| | SGLang NVFP4 abliterated (prior resident) | **TF Cyber-Frost no-loop (this recipe)** |
|---|---:|---:|
| Prose ×1 | 42.2 tok/s | **177.6–274.3 tok/s** |
| Code ×1 | 152.1 tok/s | **280.3–317.7 tok/s** |
| Prefill 16K | 20,336 tok/s | **20,960 tok/s** |
| Conc ×8 agg | 411.7 tok/s | **576.1–656.3 tok/s** |

<sub>Both legs: same harness family, 262K ctx, warmups discarded. The 177.6/280.3/576.1 cells are the original promotion gate run (`temp=0.6` bench defaults); the 274.3/317.7/656.3 cells are this matrix (`temp=0`, thinking off, median-of-3). ranges reflect sampler sensitivity, not noise.</sub>

---

## Quality & Verification

Every optimization wave is gated on executable correctness, long-context recall, host unit tests, and PTXAS register/spill audits:

| Verification Suite | Result | Details |
|---|---|---|
| [`scripts/quality_check.py`](scripts/quality_check.py) | **7 / 7 PASS** | Executable coding, math, and reasoning checks (`88–98 tok/s`) |
| [`scripts/hard_quality_eval.py`](scripts/hard_quality_eval.py) | **19 / 21** *(20 / 21 semantic)* | Hard math, 5 executable Python algorithms, logic, JSON/SQL constraints, 8K 3-needle recall, `temp=0.6` prose (`dist2=0.957`, `dist3=0.995`) |
| **Long-Context Needle Recall** | **100% PASS** | Exact recall at `4.3K`, `18.5K`, `68.1K`, `82.9K`, and `127.1K` tokens |
| **Zig Host Test Suites** | **11 / 11 PASS** | Rank graphs, draw/MTP, fused split, readout fused, MoE tiles, TP sync, non-finite guards, runtime, score, contract, and KV pool |
| **PTXAS Audit** | **0 B Spills** | Verified `sm_121` via `cuobjdump -lelf` and `nvcc 13.0` |

---

## Key Optimizations

- **Load-Time Fine-Grained `FP8G` Quantization**: Quantizes dense projections (`linear_attn`, `self_attn`, `shared_expert`), `lm_head`, Hyper-Connections (`HC_FP8=1`), and pooled layers (`POOLED_FP8=1`) to `1×64` E4M3 with FP32 scales—256× finer than the checkpoint's `128×128` routed experts.
- **Pre-Quantized W8A8 Prompt GEMMs & `BM=128/BK=64` MoE Prefill**: Quantizes activations once per layer into pre-permuted `FP8G` layout, uses `128×128` 2-stage W8A8 prompt tiles with fused SwiGLU, and `BM=128/BK=64` 3-stage MoE prefill kernels (`fn_fp8_prompt_{up,down_w}_q_128`).
- **2-CTA Cluster Split-K Hyper-Connections**: `fn_hcn_down{2,3,4}_fp8g_act_sk2` splits `K=8192 → 2×4096` with a 2-way DSMEM reduce-scatter epilogue, halving `H` bandwidth and inline norm/quant ALU (`-5.70 GB/chunk`).
- **Single-Kernel Chunked WY Tensor-Core GDN Prefill**: 2-warp register-resident `16×16` triangular block inverse + Tensor-Core MMAs (`2.14×` faster GDN prefill).
- **Attention & 128K–1M QSA Hardening**: 2-token packed `QR=16` dense attention, Tensor-Core QSA indexer, 4-CTA/SM paged sparse prefill, fused `prep`+`pool`, 12-bit QSA histogram (`4096` bins), and CTA-local SMEM compaction (~100× fewer global atomics).
- **Router Cluster Split-K & Single-Pass MTP**: `tf_route_logits_sk64` (4 CTAs/SM), bit-exact 1-pass `fn_row_best_1pass` (`1.29×–1.58×` faster), coalesced `uint4` parallel-scan `fn_row_topk`, canonical CUDA graph keys (`WINDOW_GRAPH_PARITY=1`), and early host PLE gather (`GATHER_EARLY=1`).

---

## Quick Start

### Prerequisites
- NVIDIA DGX Spark (GB10, `sm_121`) with NVIDIA Container Toolkit (`docker --gpus all`)
- CUDA 13.0+ driver
- Local Hugging Face cache containing `Qwen/Qwen4-35B-A3B-FP8` (or `Qwen/Qwen4-35B-A3B` for BF16)

### 1. Build the Container Image (First Run)

```bash
./scripts/rebuild.sh    # Builds tensorfold:source from TensorFold/Dockerfile.source
```

### 2. Download Model Weights

```bash
# Download model weights + DFlash2 drafter (~0.75 GiB) into ~/.cache/huggingface
HF_HUB_DISABLE_XET=1 hf download Qwen/Qwen4-35B-A3B-FP8 --max-workers 4
HF_HUB_DISABLE_XET=1 hf download RadixArk/Qwen4-35B-A3B-Dflash2 --max-workers 4
```

### 3. Start, Stop & Query the Server

```bash
./start.sh              # Start OpenAI-compatible server on http://0.0.0.0:8888/v1
./start.sh restart      # Restart with current scripts/config.sh or .env settings
CYBER=1 ./start.sh restart  # Load Blackfrost-AI/Cyber-Frost-35B-FP8 instead (opt-in)
./stop.sh               # Stop and remove container
```

Test the OpenAI-compatible endpoint:

```bash
curl http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-FP8",
    "messages": [{"role": "user", "content": "Explain Blackwell cluster split-K in 3 bullets."}],
    "max_tokens": 256
  }'
```

### Rebuild After CUDA / Zig Edits

```bash
./scripts/rebuild.sh                 # Rebuild Zig binary + repackage tensorfold:source
./scripts/rebuild.sh qmmf fp8_experts  # Incrementally recompile specific .cu fatbins + rebuild
```

### Benchmarks & Quality Verification

```bash
python3 scripts/bench.py              # Full decode, 4K/16K prefill, 4/8-way concurrency & MTP suite
python3 scripts/quality_check.py      # 7-task executable quality check
python3 scripts/hard_quality_eval.py  # 21-task hard math, code, logic, 8K needle & prose suite
```

---

## Configuration

All defaults live in [`scripts/config.sh`](scripts/config.sh) and can be overridden via environment variables or a local `.env` file (no rebuild required):

| Variable | Default | Description |
|---|---:|---|
| `MODEL_PRECISION` | `fp8` | `fp8` (`Qwen/Qwen4-35B-A3B-FP8`) or `bf16` (`Qwen/Qwen4-35B-A3B`) |
| `CYBER` | `0` | Opt-in: set `CYBER=1` to load [`Blackfrost-AI/Cyber-Frost-35B-FP8`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8) with [`Blackfrost-AI/Cyber-Frost-35B-DFlash2`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2) |
| `PORT` / `HOST` | `8888` / `0.0.0.0` | Server bind address and port |
| `CONTEXT` | `524288` | Default 512K context window (up to `1048576` / 1M max supported) |
| `KV_DTYPE` | `fp8` | KV cache precision (`fp8` or `bf16`) |
| `PARALLEL` | `16` | Max concurrent request streams |
| `KV_PAGES` / `KV_PAGES_ALL` | `256` / `0` | Page size (tokens) and contiguous lane-0 + paged lanes 1–15 pool (~3.89M total KV tokens / 55.43 GiB on 128 GB DGX Spark) |
| `MEMORY_RESERVE_GIB` | `2` | Host/GPU memory headroom reserve (GiB) |
| `DENSE_FP8` / `HEAD_FP8` | `1` / `1` | Load-time `1×64` `FP8G` quantization for dense projections and `lm_head` |
| `HC_FP8` / `POOLED_FP8` / `MOE_DECODE_FP8` | `1` / `1` / `1` | `FP8G` Hyper-Connections, pooled projections, and decode MoE |
| `CHUNK` | `4352` | Prefill chunk size (tokens) |
| `MTP_CONFIDENCE` / `MTP_DRAFTS` / `MTP_DRAFTS_GREEDY` | `-0.35` / `6` / `8` | Multi-token prediction speculative decoding parameters |
| `VISION` / `VISION_MAX_IMAGES` | `1` / `50` | Enable multimodal vision support |
| `LOOP_PASSES` / `LOOP_CD_OMEGA` | unset | Opt-in Looped recurrent depth (`2` or `3` passes; optional LoopCD-Hidden) |
| `DFLASH` / `DFLASH_MODEL` / `DFLASH_TAP` | `1` / `RadixArk/Qwen4-35B-A3B-Dflash2` / `6` | DFlash2 speculative drafter (default on single-GPU; set `DFLASH=0` for built-in MTP) |

---

## DFlash2 Speculative Drafter (Default)

Support for **`RadixArk/Qwen4-35B-A3B-Dflash2`** (`~0.75 GiB`, block-8 causal speculative drafter) is built into TensorFold (`flashnext`) and enabled by default (`DFLASH=1`). When `CYBER=1`, `start.sh` automatically downloads (if not cached) and uses **`Blackfrost-AI/Cyber-Frost-35B-DFlash2`**.

```bash
./start.sh restart             # Default: DFlash2 drafter (512K ctx, 16 streams)
DFLASH=0 ./start.sh restart    # Switch to built-in MTP drafter
```

---

## Looped Recurrent Depth (Opt-In)

Built-in support for **`sliderforthewin/Looped-Qwen4-35B-A3B`** (`~23 MB` BF16 sidecar, zero duplicate base weights). Disabled by default (`T=1`, standard 40-layer execution).

1. **Download sidecar adapters**:
   ```bash
   mkdir -p ~/.cache/huggingface/loop_adapters/Looped-Qwen4-35B-A3B/mlx/{default_t2,default_t3}
   for t in 2 3; do
     curl -fsSL "https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/main/mlx/default_t${t}/loop_adapter_mlx.json" \
       -o ~/.cache/huggingface/loop_adapters/Looped-Qwen4-35B-A3B/mlx/default_t${t}/loop_adapter_mlx.json
     curl -fsSL "https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/main/mlx/default_t${t}/loop_adapter_mlx.safetensors" \
       -o ~/.cache/huggingface/loop_adapters/Looped-Qwen4-35B-A3B/mlx/default_t${t}/loop_adapter_mlx.safetensors
   done
   ```

2. **Launch with `LOOP_PASSES=2` or `3`** (no rebuild needed):
   ```bash
   LOOP_PASSES=3 ./start.sh restart                      # T=3 (72 effective layers)
   LOOP_PASSES=2 ./start.sh restart                      # T=2 (56 effective layers)
   LOOP_PASSES=3 LOOP_CD_OMEGA=0.15 ./start.sh restart   # T=3 + LoopCD-Hidden
   ./start.sh restart                                    # Return to stock T=1
   ```

---

## Repository Structure

```text
.
├── start.sh                   # Launch / restart containerized TensorFold server
├── stop.sh                    # Stop and remove running container
├── LICENSE                    # Apache License 2.0
├── scripts/
│   ├── config.sh              # Default runtime flags & environment overrides
│   ├── rebuild.sh             # Incremental CUDA fatbin + Zig ReleaseFast rebuild
│   ├── bench.py               # Decode, 4K/16K prefill, 4/8-way concurrency & MTP benchmark
│   ├── quality_check.py       # 7-task executable quality check
│   └── hard_quality_eval.py   # 21-task hard math/code/logic/8K-needle/prose eval
└── TensorFold/                # TensorFold Zig + CUDA (flashnext) source tree
```

---

## Credits & Acknowledgments

- **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart** ([@tensorfold_dev](https://x.com/tensorfold_dev)) — the Zig + CUDA/Metal inference engine (`flashnext`) that this work builds on.
- **[Qwen Team](https://huggingface.co/Qwen)** — for `Qwen/Qwen4-35B-A3B` and `Qwen/Qwen4-35B-A3B-FP8`.
- **[Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)** by **Jason Titus** (`sliderforthewin`) — for the Open-Channel v4 pure-recurrence looped-depth adapter (MIT).
- **[keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark)** by **drowzeys** (Apache-2.0) & **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** by **RadixArk** — for the TensorFold DFlash2 FlashNext adaptation patches and DFlash2 drafter weights.
- **MiaAI-Lab** — DGX Spark (`sm_121`) CUDA kernel optimizations, serving recipes, benchmarks, and quality verification suite.
- **Upstream Inference Community** — kernel design inspiration from [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), and [ExLlamaV3](https://github.com/turboderp-org/exllamav3), as well as the third-party components listed in `TensorFold/LICENSES/`.

---

## License

This repository and its scripts, benchmarks, and TensorFold modifications are licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for details. Third-party components in `TensorFold/LICENSES/` and upstream model weights (`Qwen/Qwen4-35B-A3B-FP8`) remain subject to their respective licenses.
