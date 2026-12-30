---
license: other
license_name: hai-def
license_link: https://developers.google.com/health-ai-developer-foundations/terms
base_model: google/medgemma-2-26B-A4B-it
tags:
- medgemma
- gemma4
- derisked
- nvfp4
- basalt
- rtx-pro-6000
- sm_120
---

# MedGemma-2 26B A4B Derisked — Basalt NVFP4 (drafter)

![MedGemma-2 26B A4B Derisked — Basalt NVFP4 on RTX PRO 6000 Blackwell](https://github.com/gsgun/LLMRecipes/raw/main/medgemma2-26b-a4b-derisked-basalt-rtx-pro-6000/banner.webp)

Basalt v0.11.0 NVFP4 pack of `google/medgemma-2-26B-A4B-it`, quantized **once**
from pristine BF16 with **no abliteration edit**. Drafter (gemma-4-26B-A4B-it-
assistant) embedded. Serving recipe:
https://github.com/gsgun/LLMRecipes/tree/main/medgemma2-26b-a4b-derisked-basalt-rtx-pro-6000

## Files

| File | SHA256 | GPU placed | RAM spill |
|---|---|---|---|
| `MedGemma-2-26B-A4B-it-derisked-drafter.basalt` | `7fcbfc9a492060052d44cd30ea372d943ee858bde03714a0e773ebe518849617` | 14.6 GiB | 1.4 GiB experts |

On-disk: 18,425,227,569 bytes (17.16 GiB). 10 sections, build 767.2 s.

## Serve (RTX PRO 6000 Blackwell, sm_120, driver 621.14)

```
basalt serve MedGemma-2-26B-A4B-it-derisked-drafter.basalt --gpu 0 --kv fp8 --max-context 262144 --max-running 6 --vision dynamic --host 0.0.0.0 --port 8894
```

## Measured bench (paired A/B vs ablit, sequential legs)

Greedy (temperature=0), shared GPU (Glimmer :8888 + ComfyUI :8188 resident).
Decode = server `predicted_per_second`.

| Arm | Median decode | Draft acceptance | JSON @512 (25 prompts) |
|---|---|---|---|
| Derisked :8894 | **410.0 tok/s** (range 193.2–669.7) | 55.4% (2113/3814) | **25/25 (100%)**, median out 139 tok |
| Ablit :8892 | 422.0 tok/s | 60.6% | 23/25 (92%), median out 261 tok |

Derisked also scored 0% boundary refusals and 0% coherence repetition on the
paired gate, and a median request time of 0.36 s vs 0.64 s for ablit. ΔKLD was
not measured (Basalt has no saved-logit path); the gate used schema / boundary /
coherence paired checks only.

## Placement

`placed cuda0 14.6 GiB / ram 1.4 GiB` — identical expert spill to the ablit
pack. `--kv-pool full` does not move the RAM-expert spill; it only pre-allocates
KV (9.36 GiB held from start). Default `--kv-pool on` (elastic) is recommended.

## License

Weights under HAI-DEF Terms of Use (see base model). Not an official Google
model. No abliteration edit was applied; this pack is a direct NVFP4 quant of
the pristine BF16 base.
