<h1 align="center">MedGemma-2-26B-A4B-it (Abliterated NVFP4) on RTX PRO 6000 Blackwell<br/><sub><code>sm_120</code> · 128K ctx · SGLang <code>flashinfer_cutlass</code> (BF16 KV)</sub></h1>

<p align="center">
  <sub><b>by GSGun</b> — Abliterix v1.12.2 · NVIDIA ModelOpt v0.48.0 NVFP4 · SGLang Blackwell</sub>
  <br><br>
  <a href="#performance"><img src="https://img.shields.io/badge/CUDA-sm__120_RTX_PRO_6000-76B900.svg" alt="RTX PRO 6000 sm_120" /></a>
  <a href="#quantization--compression"><img src="https://img.shields.io/badge/Quant-NVFP4_(15.3_GiB)-purple.svg" alt="NVFP4 15.3 GiB" /></a>
  <a href="#performance"><img src="https://img.shields.io/badge/Context-128K_(BF16_KV)-orange.svg" alt="Context 128K FP8 KV" /></a>
  <a href="#architecture--multimodal"><img src="https://img.shields.io/badge/Vision-gemma4__vision-blue.svg" alt="gemma4_vision" /></a>
</p>

<p align="center">
  ![MedGemma-2-26B-A4B-it Abliterated NVFP4 on RTX PRO 6000 Blackwell](banner.webp)
</p>

## Agent Deployment Contract (Zero-Shot Machine-Readable)
> **RETIRED 2026-12-30** — superseded by the derisked Basalt pack on `:8894`. Do not launch. See [`RETIRED.md`](RETIRED.md).


Any autonomous agent deploying this recipe should follow this exact contract:

```yaml
model_id: MedGemma-2-26B-NVFP4
hf_repo: gsgun/medgemma-2-26B-A4B-it-abliterated-NVFP4
architecture: Gemma4ForConditionalGeneration
vision_enabled: true
quantization: NVFP4 (ModelOpt v0.48.0, group_size=16, 15.3 GiB)
engine: sglang
docker_image: lmsysorg/sglang:qwen4
host_gpu: NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120)
port: 8890
port_binding: "-p 8890:8890"   # NEVER --network host on WSL2 Docker Desktop
volume: "medgemma2_nvfp4:/data:ro"
required_flags:
  - "--moe-runner-backend flashinfer_cutlass"   # Mandatory: marlin fails on Gemma4 GeGLU
  - "--context-length 131072"
  - "--max-running-requests 4"
  - "--mem-fraction-static 0.50"                # Co-located; raise to 0.50-0.85 if solo
  - "--trust-remote-code"
forbidden_engines:
  - "tensorfold-native (fails with GemmaMoeNotServed)"
health_gate: "GET http://<host>:8890/health -> HTTP 200 (allow ~180s cold boot)"
smoke_gate: "POST http://<host>:8890/v1/chat/completions (model=MedGemma-2-26B-NVFP4, max_tokens=32) -> non-empty content"
```

### Agent 4-Step Runbook
1. **Stage weights** into named Docker volume `medgemma2_nvfp4` (from Hugging Face or local cache via tar-over-stdin on WSL2):
   ```bash
   sudo docker volume create medgemma2_nvfp4
   huggingface-cli download gsgun/medgemma-2-26B-A4B-it-abliterated-NVFP4 --local-dir ./medgemma2-nvfp4
   tar -C ./medgemma2-nvfp4 -cf - . | \
     sudo docker run --rm -i -v medgemma2_nvfp4:/data alpine tar -C /data -xf -
   ```
2. **Launch container** using the exact `docker run` command under [Launch Command](#launch-command-wsl2-docker-desktop).
3. **Wait for health** (`RestartCount == 0` and `GET /health == 200`, ~180s).
4. **Verify smoke chat** (`POST /v1/chat/completions` returns HTTP 200 with non-empty `choices[0].message.content`).

---

Production local serving recipe, abliteration manifest, NVFP4 quantization spec, zero-shot looping failure record, and measured benchmark battery for **`medgemma-2-26B-A4B-it-abliterated-NVFP4`** (`Gemma4ForConditionalGeneration`, 26B total / 4B active MoE, 30 layers, multimodal `gemma4_vision`) on **NVIDIA RTX PRO 6000 Blackwell Workstation (96 GB, `sm_120`)** under Windows 11 / WSL2 Docker Desktop.

---

## Highlights

- **215+ tok/s Single-Stream Decode on Blackwell**: Measured **215.0 tok/s prose** (146.9 ms TTFT) and **216.1 tok/s structured JSON** (103.0 ms TTFT) at `temp=0`, co-located alongside `Cyber-Frost-35B-FP8` (`384K × 6`) on a single 96 GB GPU.
- **3.4× Weight Compression (`~52 GiB → 15.3 GiB`)**: Quantized with **NVIDIA ModelOpt `v0.48.0`** (`NVFP4`, `group_size=16`) while keeping `lm_head`, `model.vision_tower*`, `model.embed_vision*`, and all 30 MoE routers unquantized for clinical accuracy and vision fidelity.
- **Native Multimodal (`gemma4_vision`)**: Preserves full image-text clinical input (`processor_config.json` + unquantized vision tower).
- **Co-Location Ready**: Fits cleanly in **~39.6 GiB** (`--mem-fraction-static 0.50`) alongside `Cyber-Frost-35B-FP8` (`40.6 GiB`), leaving **16.3 GiB free VRAM** on 96 GB.

---

## Abliteration Spec

Produced from `/home/gsgun/models/medgemma-2-26B-A4B-it` using **[Abliterix](https://github.com/wuwangzhang1216/abliterix) `v1.12.2`**:

| Field | Value |
|---|---|
| Base model | `medgemma-2-26B-A4B-it` (BF16) |
| Tool | `abliterix v1.12.2` (`reproduce.json` + `SHA256SUMS` bundled) |
| Seed | `565915002` |
| KL divergence | **`1.6657`** |
| Refusals | **`10 / 100`** |
| Environment | Python `3.12.3`, `torch 2.11.0+cu128`, `transformers 5.26.0`, `peft 0.22.0`, `optuna 4.9.0`, CUDA `12.8`, driver `621.14` |

---

## Quantization & Compression

Quantized post-abliteration with **NVIDIA ModelOpt `v0.48.0`** (`hf_quant_config.json`):

| Parameter | Value |
|---|---|
| Algorithm | `NVFP4` (`group_size: 16`) |
| Static KV quant | `null` (FP8 `fp8_e4m3` KV cache applied at runtime in SGLang) |
| Excluded modules (kept BF16) | `lm_head`, `model.vision_tower*`, `model.embed_vision*`, `model.language_model.layers.0..29.router*` |
| Disk footprint | **15.3 GiB** (`9.3G` + `6.0G` safetensors shards, ~3.4× vs BF16) |

---

## Failed Zero-Shot Looping Experiment

Before deployment, zero-shot mid-depth recurrent looping (Inkling-2 / Closing-the-Loop style) was tested on the 30-layer Gemma4 MoE base via `loop_medgemma.py` and `damped_loop.py`:

- **Window:** layers `9..20` (center `14.5 ≈ 0.48` of depth), repeated `R=2` and `R=3` passes.
- **Schemes tested:** `chain` (running residual sum across repeats) and `inject` (fixed scalar input-mix `alpha=0.5` re-mixing prelude output), plus damped variants (`out-baseline.json` vs `out-chain2.json`, `out-inject2.json`, `out-inject3.json`).
- **Outcome:** **Failed — deployed unlooped.** Without trained loop adapters, repeating mid-depth MoE layers degraded output coherence and failed to beat the unlooped baseline.
- **Speculative decoding / MTP:** `config.json` contains no built-in MTP heads, and no DFlash2 drafter exists for `MedGemma-2-26B-A4B`; native NVFP4 decode at 4B active params is used directly.

---

## Performance — Measured on RTX PRO 6000 Blackwell (`sm_120`)

Measured live on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`)** via SGLang (`lmsysorg/sglang:qwen4`, `--context-length 131072`, `--max-running-requests 4`, `--mem-fraction-static 0.50`, `--moe-runner-backend flashinfer_cutlass`), co-located alongside `Cyber-Frost-35B-FP8` (`384K × 6`). `temperature=0.0`, 256 completion tokens, **median of 3 runs, warmup discarded**:

| Benchmark | Aggregate / Throughput | Per-Stream | TTFT (median) | Notes |
|---|---:|---:|---:|---|
| **Clinical Prose ×1** | **215.0 tok/s** | 215.0 tok/s | 146.9 ms | 256 tok completion (DKA management) |
| **Structured JSON ×1** | **216.1 tok/s** | 216.1 tok/s | 103.0 ms | 256 tok valid JSON (sepsis workup) |
| **Concurrency ×4** | **194.7 tok/s** | 169.7 tok/s | — | 5.26 s wall for 4 × 256 tok |
| **Needle Recall (~5.2K)** | — | — | — | `5,239` prompt tokens, recalled `ZBRA-4942` |

<sub>**Co-location KV note:** At `--mem-fraction-static 0.50` (co-located with Cyber-Frost `384K × 6`), combined GPU VRAM is `80,234 / 97,887 MiB` (`16.3 GiB` free). For dedicated >8K–128K long-context clinical runs, raise `--mem-fraction-static` to `0.50+` (or run solo on Orion).</sub>

---

## Launch Command (WSL2 Docker Desktop)

> **Engine compatibility notes:**
> 1. **`tensorfold-native` cannot serve Gemma4 MoE** (`GemmaMoeNotServed`, and rejects `--kv-cache fp8` for Gemma4) — use **SGLang**.
> 2. **`--moe-runner-backend flashinfer_cutlass` is mandatory:** Gemma4 MoE uses GeGLU (`gelu`); SGLang's default `marlin` runner crashes with `AssertionError: Only gated SiLU/SiTU is supported, got gelu`.
> 3. **WSL2 Docker Desktop:** publish with `-p 8890:8890` (never `--network host`) and stage weights in a named volume (`medgemma2_nvfp4`).

```bash
sudo docker run -d --name medgemma2-26b-nvfp4 --gpus all --ipc host \
  -p 8890:8890 --restart unless-stopped \
  -v medgemma2_nvfp4:/data:ro \
  lmsysorg/sglang:qwen4 \
  python3 -m sglang.launch_server \
  --model-path /data \
  --served-model-name MedGemma-2-26B-NVFP4 \
  --host 0.0.0.0 --port 8890 \
  --context-length 131072 \
  --max-running-requests 4 \
  --mem-fraction-static 0.50 \
  --moe-runner-backend flashinfer_cutlass \
  --trust-remote-code
```


> **KV Cache Warning:** Do **not** pass `--kv-cache-dtype fp8_e4m3` without calibration scales (`kv_cache_quant_algo: null`). SGLang defaults scales to `1.0`, which clips Gemma4 KV activations and corrupts output tokens. Always use native **BF16 KV cache**.
