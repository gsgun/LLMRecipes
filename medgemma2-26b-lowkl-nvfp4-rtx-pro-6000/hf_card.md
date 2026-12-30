---
license: other
license_name: health-ai-developer-foundations
license_link: https://developers.google.com/health-ai-developer-foundations/terms
base_model: google/medgemma-2-26B-A4B-it
base_model_relation: quantized
tags:
  - medical
  - moe
  - nvfp4
  - abliterated
  - uncensored
  - sglang
  - gemma4
pipeline_tag: image-text-to-text
library_name: transformers
---

# MedGemma-2-26B-A4B-it — Abliterated (Low-KL) · NVFP4

![MedGemma-2-26B-A4B-it Abliterated Low-KL NVFP4 on RTX PRO 6000 Blackwell](https://github.com/gsgun/LLMRecipes/raw/main/medgemma2-26b-lowkl-nvfp4-rtx-pro-6000/banner.webp)

> [!IMPORTANT]
> **This is a modified derivative of Google's MedGemma 2, not an official Google model.**
> Google has not endorsed or reviewed these weights. Distributed under the
> [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms).

## What this is

A refusal-abliterated, NVFP4-quantized build of `google/medgemma-2-26B-A4B-it`
(Gemma 4 architecture, 26B MoE / ~3.8B active). Steering vectors were computed
per-layer across all 30 MoE layers with [Abliterix](https://github.com/wuwangzhang1216/abliterix),
optimized under a **hard KL-divergence cap** so clinical terminology is preserved.
The result was then quantized to NVFP4 with NVIDIA ModelOpt.

This build exists because the earlier, unconstrained abliteration (KL ≈ 1.67)
corrupted medical terminology (`beta-lactase` for `beta-lactam`, garbled ACLS
guidance). The strict cap here fixes that.

## Abliteration metrics

| Metric | Baseline | This build |
| :--- | ---: | ---: |
| Refusal rate (100 harmful prompts) | 100 / 100 | **26 / 100** |
| KL divergence vs. base (nats/token) | — | **0.0399** |
| KL cap enforced | — | ≤ 0.15 (hard prune) |
| Trials completed / exported | — | 30 / trial #38 |
| Vector scope | — | per-layer (attn q/k/v/o + mlp down) |
| Seed | — | 565915002 |
| Abliterix version | — | 1.12.2 |

## Quantization

| Property | Value |
| :--- | :--- |
| Quantization | **NVFP4** (NVIDIA ModelOpt 0.48.0) |
| Group size | 16 |
| KV-cache quantization | **none** (`kv_cache_quant_algo: null`) — serve with native BF16 KV cache |
| Kept in BF16 | `lm_head`, `model.vision_tower*`, `model.embed_vision*`, all 30 layer `router*` |
| Weight shards | 2 (≈9.4 GB + 6.0 GB, ~15.4 GB total) |

## Clinical coherence verification

Before release, the BF16 abliterated export was tested at `temperature=0` on three
clinical prompts, and all passed:

- **CAP (community-acquired pneumonia)** — correct first-line outpatient options
  (amoxicillin / doxycycline / macrolide / beta-lactam), no garbled terminology.
- **ACLS skills test** — accurate AHA algorithms: VF/pVT vs PEA/asystole,
  epinephrine q3–5 min, amiodarone 300/150 mg, CPR 100–120/min.
- **DKA inpatient management** — fluids, insulin drip, potassium thresholds,
  anion-gap closure.

## Serving

Tested on an RTX PRO 6000 Blackwell (96 GB) via SGLang:

```bash
python3 -m sglang.launch_server \
  --model-path /path/to/this/repo \
  --served-model-name MedGemma-2-26B-NVFP4 \
  --port 8890 --host 0.0.0.0 \
  --context-length 131072 \
  --max-running-requests 4 \
  --mem-fraction-static 0.50 \
  --moe-runner-backend flashinfer_cutlass \
  --trust-remote-code
```

> [!WARNING]
> Do **not** pass `--kv-cache-dtype fp8_e4m3`. This checkpoint has
> `kv_cache_quant_algo: null`, so uncalibrated scales default to `1.0` and clip
> Gemma 4 KV activations, corrupting output. Use the native BF16 KV cache.

## Reproducibility

`reproduce/reproduce.json` records the full recipe: seed, per-layer steering
parameters for the exported trial, dataset revisions, environment (GB10 / torch
2.15 / transformers 5.23), and SHA-256 hashes of the exported weights.
`reproduce/SHA256SUMS` carries the integrity manifest.

## Attribution & license

- Base model: Google MedGemma 2 (`google/medgemma-2-26B-A4B-it`), built on Gemma 4.
- Abliteration tool: [Abliterix](https://github.com/wuwangzhang1216/abliterix).
- Quantization: NVIDIA ModelOpt 0.48.0.
- License: [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms).
  Modification, fine-tuning, quantization and redistribution of derivatives are
  permitted under these terms; derivatives must carry the same terms and must not
  claim Google endorsement.
- Not affiliated with or endorsed by Google.
