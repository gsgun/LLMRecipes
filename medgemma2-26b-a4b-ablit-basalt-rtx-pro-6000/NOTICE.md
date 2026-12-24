# Licenses and attributions for this recipe directory.

## Base model weights
Google MedGemma 2 (`google/medgemma-2-26B-A4B-it`) is distributed under the
Health AI Developer Foundations (HAI-DEF) Terms of Use:
https://developers.google.com/health-ai-developer-foundations/terms

The abliterated weights are a derivative produced under those terms. Derivatives
must be redistributed under the same HAI-DEF terms, must retain Google's notices,
and must not be presented as an official Google model. Google has not endorsed
this build.

## Abliteration tool
Abliterix v1.12.2 — https://github.com/wuwangzhang1216/abliterix (Apache-2.0).
Reproduction manifest shipped in `reproduce/` per its verification format.

## Drafter weights
Gemma-4 26B A4B assistant (`~/models/gemma-4-26B-A4B-it-assistant` on orion),
packed into the drafter pack by the Basalt converter
`basalt-src/tools/convert/checkpoint_gemma4.py` (vision-tower gate patched).

## Serving stack
Basalt v0.11.0 (`basalt-v0.11.0-linux-x64`) — see the Basalt repository
license/attributions in the upstream release.

## This recipe (documentation, scripts, notes)
Apache-2.0 — Copyright (c) 2026 GSGun.
