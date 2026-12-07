#Licenses and attributions for this recipe directory.

## Base model weights
Google MedGemma 2 (`google/medgemma-2-26B-A4B-it`) is distributed under the
Health AI Developer Foundations (HAI-DEF) Terms of Use:
https://developers.google.com/health-ai-developer-foundations/terms

The quantized/abliterated weights referenced by this recipe are a derivative
produced under those terms. Derivatives must be redistributed under the same
HAI-DEF terms, must retain Google's notices, and must not be presented as an
official Google model. Google has not endorsed this build.

## Abliteration tool
Abliterix v1.12.2 — https://github.com/wuwangzhang1216/abliterix (Apache-2.0).
Reproduction manifest shipped in `reproduce/` per its verification format.

## Quantization
NVIDIA ModelOpt 0.48.0 (NVIDIA Model Optimizer) — NVIDIA software license, used
to produce `hf_quant_config.json` and NVFP4 weight packing.

## Serving stack
SGLang (`lmsysorg/sglang`, Apache-2.0) on `lmsysorg/sglang:qwen4` container image
(NVIDIA NGC container license terms apply to that image).

## This recipe (documentation, scripts, notes)
Apache-2.0 — Copyright (c) 2026 GSGun.
