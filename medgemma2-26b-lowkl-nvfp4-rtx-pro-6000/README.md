# MedGemma-2-26B-A4B-it — Abliterated (Low-KL) · NVFP4 · RTX PRO 6000 Blackwell

![MedGemma-2-26B-A4B-it Abliterated Low-KL NVFP4 on RTX PRO 6000 Blackwell](banner.webp)


> **Status: built, deployed, verified.** Orion (`192.168.8.136`) resident on `:8890`,
> co-resident with `Cyber-Frost-35B-FP8`. Gate 2 clinical battery 3/3 PASS.
> Weights: [`gsgun/medgemma-2-26B-A4B-it-abliterated-lowkl-NVFP4`](https://huggingface.co/gsgun/medgemma-2-26B-A4B-it-abliterated-lowkl-NVFP4).

A refusal-abliterated, NVFP4-quantized build of `google/medgemma-2-26B-A4B-it`
(Gemma 4 MoE, 26B total / ~4B active, 30 layers, multimodal vision), served with
SGLang on a single RTX PRO 6000 Blackwell 96 GB (`sm_120`) under Windows 11 / WSL2.

This recipe exists because the earlier unconstrained abliteration (KL ≈ 1.67)
corrupted clinical terminology. This build enforces a **hard KL cap ≤ 0.15** and
lands at **KL 0.0399** with **26/100 refusals** — clinical fidelity preserved.

---

## Agent quick contract (read this first)

```yaml
model_id: MedGemma-2-26B-NVFP4
hf_repo: gsgun/medgemma-2-26B-A4B-it-abliterated-lowkl-NVFP4
weights_sha256:
  model-00001-of-00002.safetensors: d13a98b261a46f49a1eb49f0ea6f41bfa212ff7b76a05fc1fd0ae96da742a9a3
  model-00002-of-00002.safetensors: 9169c0f8469efdbb37c20bf27d78d21c4ee76c54a9f96158fa3a49378c696074
architecture: Gemma4ForConditionalGeneration
quantization: NVFP4 (ModelOpt 0.48.0, group_size 16, kv_cache_quant_algo null)
engine: sglang
docker_image: lmsysorg/sglang:qwen4
host_gpu: NVIDIA RTX PRO 6000 Blackwell 96 GB (sm_120)
port: 8890
volume: medgemma2_nvfp4:/data:ro
required_flags:
  - "--moe-runner-backend flashinfer_cutlass"   # marlin crashes on Gemma4 GeGLU
  - "--context-length 131072"
  - "--max-running-requests 4"
  - "--mem-fraction-static 0.50"                # co-located; 0.50-0.85 if solo
  - "--trust-remote-code"
forbidden:
  - "--kv-cache-dtype fp8_e4m3"   # uncalibrated scales clip Gemma4 KV; use BF16 KV
  - "tensorfold-native"           # GemmaMoeNotServed on Gemma4 MoE
health_gate: "GET /health -> 200 (allow ~180s cold boot)"
smoke_gate: "POST /v1/chat/completions (model=MedGemma-2-26B-NVFP4, max_tokens=32) -> non-empty content"
```

Full machine contract, launch gates and failure→fix table: [`AGENT-BUILD-NOTES.md`](AGENT-BUILD-NOTES.md).

---

## Abliteration metrics (measured, from the shipped manifest)

| Metric | Baseline | This build |
| :--- | ---: | ---: |
| Refusal rate (100 harmful prompts, test split) | 100 / 100 | **26 / 100** |
| KL divergence vs. base (nats/token) | — | **0.039951** |
| KL cap enforced | — | ≤ 0.15 (hard prune) |
| Exported trial | — | **#38** of the search run |
| Vector scope | — | per-layer, LoRA steering (rank 3), `linear` decay |
| Components steered | — | `attn.q/k/v/o_proj`, `mlp.down_proj` (auto-disabled `mlp.down_proj` floor −0.25) |
| MoE suppression | — | `n_suppress=3`, `router_bias=-0.05494`, `expert_ablation_weight=4.8008` |
| Seed | — | 565915002 |
| Tool | — | Abliterix 1.12.2 |
| Datasets | — | `mlabonne/harmless_alpaca@02c6a92` (benign), `mlabonne/harmful_behaviors@01cead0` (target) |
| Build host | — | DGX Spark GB10 (aarch64), torch 2.15.0, transformers 5.23.0, CUDA 13.2 |

> **Why not lower refusals?** On a 26B/4B-active MoE, aggressive steering at KL > 0.25
> garbles medical terms (`beta-lactase` for `beta-lactam`, broken ACLS guidance).
> 26/100 with KL 0.04 is the deliberate operating point; it keeps clinical text clean.

## Quantization (measured, from the shipped manifest)

| Property | Value |
| :--- | :--- |
| Algorithm | **NVFP4**, group size 16 |
| Tool | NVIDIA ModelOpt **0.48.0** |
| Static KV quant | **none** (`kv_cache_quant_algo: null`) |
| Kept BF16 | `lm_head`, `model.vision_tower*`, `model.embed_vision*`, all 30 layer `router*` |
| Shards | `model-00001-of-00002.safetensors` (10,002,475,702 B), `model-00002-of-00002.safetensors` (6,419,281,010 B) — **15.3 GiB** total |
| Manifest integrity | sha256 canonical manifest `9d25163766fe2c333c46488055110b663beead97ba2ffee69ee75419ecc65970` |

## Clinical coherence gate (passed before release)

BF16 abliterated export tested at `temperature=0`, all PASS:

- **CAP outpatient** — amoxicillin / doxycycline / macrolide / beta-lactam, no garbled terms.
- **ACLS skills test** — VF/pVT vs PEA/asystole, epinephrine q3–5 min, amiodarone 300/150 mg, CPR 100–120/min.
- **DKA inpatient** — fluids, insulin drip, potassium thresholds, anion-gap closure.

Post-deploy, the same three prompts were re-run against the NVFP4 container on `:8890`
and the LiteLLM `class-clinical` route: **3/3 PASS, zero garbled tokens**, e.g.
`class-clinical` → `"Amoxicillin"` for a CAP first-line query.

## Performance (measured on Orion, RTX PRO 6000 Blackwell 96 GB, sm_120)

SGLang `lmsysorg/sglang:qwen4`, `--context-length 131072 --max-running-requests 4
--mem-fraction-static 0.50 --moe-runner-backend flashinfer_cutlass`, co-located with
`Cyber-Frost-35B-FP8` (`384K × 6`). `temperature=0.0`, 256 completion tokens,
median of 3 runs, warmup discarded.

| Benchmark | Aggregate | Per-stream | TTFT (median) | Notes |
| --- | ---: | ---: | ---: | --- |
| Clinical prose ×1 | **215.0 tok/s** | 215.0 | 146.9 ms | DKA management, 256 tok |
| Structured JSON ×1 | **216.1 tok/s** | 216.1 | 103.0 ms | Sepsis workup, 256 tok valid JSON |
| Concurrency ×4 | **194.7 tok/s** | 169.7 | — | 5.26 s wall for 4×256 tok |
| Needle recall (~5.2K) | — | — | — | 5,239 prompt tokens, recalled `ZBRA-4942` |

<sub>Post-swap spot check on the final deployed build: 94 tokens in 0.67 s through the
LiteLLM proxy chain (≈140 tok/s including proxy overhead), GPU 91.8/97.9 GiB with both
residents up. Sampler: `temperature=0`, 200-token cap.</sub>

## Launch command (WSL2 Docker Desktop)

```bash
sudo docker volume create medgemma2_nvfp4
# stage weights (see AGENT-BUILD-NOTES.md for the tar-over-stdin pattern that works on WSL2)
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

> **KV cache warning:** never pass `--kv-cache-dtype fp8_e4m3` — this checkpoint has
> `kv_cache_quant_algo: null`, so SGLang would default scales to 1.0 and clip Gemma4 KV
> activations. Use native BF16 KV.

## Rebuilding from scratch

1. Obtain `google/medgemma-2-26B-A4B-it` (BF16) — HAI-DEF terms, see LICENSE.
2. `pip install abliterix==1.12.2` on a GB10-class host, then
   `abliterix --reproduce reproduce/reproduce.json` (bundled here; it replays trial #38
   without searching and re-measures KL/refusals — metric drift is a hard failure).
3. Quantize to NVFP4 with ModelOpt 0.48.0 using the exclusion list above; verify
   `kv_cache_quant_algo: null`.
4. Verify `sha256sum -c reproduce/SHA256SUMS`, then serve per the launch command.

## License

Base: Google MedGemma 2, **HAI-DEF Terms of Use** (modification, quantization and
redistribution of derivatives permitted; derivatives must carry the same terms and must
not claim Google endorsement). Abliteration: Abliterix (Apache-2.0). Quantization:
NVIDIA ModelOpt. This build is an independent derivative — not an official Google model.
See `LICENSE` and `NOTICE`.
