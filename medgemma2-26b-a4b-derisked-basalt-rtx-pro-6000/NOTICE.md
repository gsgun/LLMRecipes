# Licenses and attributions for this model.

## Base model weights
Google MedGemma 2 (`google/medgemma-2-26B-A4B-it`) is distributed under the
Health AI Developer Foundations (HAI-DEF) Terms of Use:
https://developers.google.com/health-ai-developer-foundations/terms

This pack is a direct NVFP4 quant of the pristine BF16 base. No abliteration,
LoRA, or weight edit was applied. Derivatives must be redistributed under the
same HAI-DEF terms, must retain Google's notices, and must not be presented as
an official Google model. Google has not endorsed this build.

## Drafter weights
Gemma-4 26B A4B assistant (`~/models/gemma-4-26B-A4B-it-assistant` on orion),
packed into the drafter pack by the Basalt converter
`basalt-src/tools/convert/checkpoint_gemma4.py` (vision-tower gate patched).

## Serving stack
Basalt v0.11.0 (`basalt-v0.11.0-linux-x64`) — see the Basalt repository
license/attributions in the upstream release.

## This card (documentation)
Apache-2.0 — Copyright (c) 2026 GSGun.
