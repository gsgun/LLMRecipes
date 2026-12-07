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

## Performance

Measured on **1× NVIDIA DGX Spark (GB10 `sm_121`)** via SparkDash — `Qwen4-35B-FP8`, 512K context, FP8 KV cache, `temperature=0.7`, `top_k=20`, thinking on.

### Decode Throughput — Prose (`MTP` vs. Opt-In `DFlash2`)

| Concurrency | MTP Agg (/ Stream) | MTP TTFT | DFlash2 Agg (/ Stream) | DFlash2 TTFT |
|---|---:|---:|---:|---:|
| **×1** | 70.9 tok/s *(70.9/str)* | 83 ms | **79.4 tok/s** *(79.4/str)* | 93 ms |
| **×2** | **107.8 tok/s** *(58.0/str)* | 133 ms | 104.6 tok/s *(53.8/str)* | 140 ms |
| **×4** | **155.1 tok/s** *(41.0/str)* | 222 ms | 146.2 tok/s *(39.6/str)* | 234 ms |
| **×8** | **231.4 tok/s** *(32.2/str)* | 397 ms | 190.1 tok/s *(27.9/str)* | 424 ms |
| **×16** | — | — | **233.2 tok/s** *(15.5/str)* | 812 ms |

<sub>*Note: Speculative decode throughput scales with draft acceptance rate and varies with prompt entropy — high-entropy creative/open-ended chat typically runs ~55–65 tok/s, while structured prose and code reach ~75–86+ tok/s. On low-acceptance prompts or high concurrency (`×8`), built-in MTP (`DFLASH=0`) can outperform DFlash2 because MTP uses CUDA decode graphs (`DECODE_GRAPH=1`), whereas DFlash2 disables decode graphs (`DECODE_GRAPH=0`).*</sub>

### Decode Throughput — Code (`MTP` vs. Opt-In `DFlash2`)

| Concurrency | MTP Agg (/ Stream) | MTP TTFT | DFlash2 Agg (/ Stream) | DFlash2 TTFT |
|---|---:|---:|---:|---:|
| **×1** | 85.0 tok/s *(85.0/str)* | 131 ms | **86.1 tok/s** *(86.1/str)* | 136 ms |
| **×2** | 111.5 tok/s *(61.1/str)* | 194 ms | **148.7 tok/s** *(80.0/str)* | 198 ms |
| **×4** | 156.7 tok/s *(44.1/str)* | 321 ms | **172.7 tok/s** *(49.2/str)* | 345 ms |
| **×8** | **223.5 tok/s** *(31.4/str)* | 583 ms | 202.6 tok/s *(31.5/str)* | 607 ms |

### Prefill Throughput — 4K to 256K Context (`MTP` vs. Opt-In `DFlash2`)

| Context | Prompt Tokens | MTP Prefill (TTFT) | DFlash2 Prefill (TTFT) |
|---|---:|---:|---:|
| **4K** | ~4,145 | **6,534.8 tok/s** *(757 ms)* | 6,443.8 tok/s *(764 ms)* |
| **8K** | 8,243 | 5,707.8 tok/s *(1.57 s)* | **5,775.9 tok/s** *(1.55 s)* |
| **16K** | ~16,430 | 5,387.6 tok/s *(3.17 s)* | **5,550.6 tok/s** *(3.08 s)* |
| **32K** | ~32,820 | 5,288.7 tok/s *(6.33 s)* | **5,377.7 tok/s** *(6.22 s)* |
| **64K** | ~65,585 | 4,939.8 tok/s *(13.40 s)* | **5,064.7 tok/s** *(13.07 s)* |
| **128K** | 131,121 | 4,802.7 tok/s *(27.42 s)* | **4,953.1 tok/s** *(26.59 s)* |
| **256K** | ~262,195 | 4,526.9 tok/s *(58.04 s)* | **4,654.9 tok/s** *(56.45 s)* |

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
