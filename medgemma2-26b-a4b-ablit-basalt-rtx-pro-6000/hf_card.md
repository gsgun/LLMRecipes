---
license: other
license_name: hai-def
license_link: https://developers.google.com/health-ai-developer-foundations/terms
base_model: google/medgemma-2-26B-A4B-it
tags:
- medgemma
- gemma4
- abliterated
- nvfp4
- basalt
- rtx-pro-6000
- sm_120
---

# MedGemma-2 26B A4B Abliterated — Basalt NVFP4

![MedGemma-2 26B A4B Abliterated — Basalt NVFP4 on RTX PRO 6000 Blackwell](https://github.com/gsgun/LLMRecipes/raw/main/medgemma2-26b-a4b-ablit-basalt-rtx-pro-6000/banner.webp)

Basalt v0.11.0 NVFP4 packs of `google/medgemma-2-26B-A4B-it` after Abliterix
v1.12.2 abliteration. Serving recipe:
https://github.com/gsgun/LLMRecipes/tree/main/medgemma2-26b-a4b-ablit-basalt-rtx-pro-6000

## Files

| File | SHA256 | GPU placed | RAM spill |
|---|---|---|---|
| `MedGemma-2-26B-A4B-it-abliterated.basalt` (no-drafter) | `11de7e63088aaff872b9046277a55335251d15bd57a4fdd99fbf88615d209260` | 14.2 GiB | 1.4 GiB experts |
| `MedGemma-2-26B-A4B-it-abliterated-drafter.basalt` | `70d77e703a29d4e10d6abe76e5751682090704d6e9fca0b0ec04690cff97cf25` | 14.6 GiB | 1.4 GiB experts |

## Serve (RTX PRO 6000 Blackwell, sm_120, driver 621.14)

Drafter (:8892):

```
basalt serve MedGemma-2-26B-A4B-it-abliterated-drafter.basalt --gpu 0 --kv fp8 --max-context 262144 --max-running 6 --vision dynamic --host 0.0.0.0 --port 8892
```

No-drafter fallback (:8893, images=off): same flags minus `--vision dynamic`,
plus `--kv-pool on`, pack `MedGemma-2-26B-A4B-it-abliterated.basalt`.
`--kv-pool full` was tested on :8894 and did not move the 1.4 GiB RAM-expert
spill to GPU (identical `placed cuda0 14.2GiB / ram=1.4GiB`); it only
pre-allocates KV (9.36 GiB held from start).

## Measured bench

Greedy (temperature=0), max_tokens=200, context 262144, `--kv fp8`,
`--max-running 6`, shared GPU (Glimmer :8888 + ComfyUI :8188 resident).

| Arm | Decode tok/s (server `predicted_per_second`) |
|---|---|
| No-drafter :8893 | **257.8 median** (n=6, range 217.4–288.0) |
| Drafter :8892 | **384.2 median** (n=6, range 293.6–445.3) — draft acceptance 714/1243 |

cuda-xray `llmprobe` ABBA (3 clinical prompts, 3 blocks) slots: baseline
251.6, candidate 303.2 tok/s median; run gate `REJECTED_DRIFT` (telemetry
sampled on strix, GPU on orion; baseline drift 13.8%/23.9% vs 5% gate),
output parity 3/3. Load ~100–150 MB/s, ~135–183 s.

## License

Weights under HAI-DEF Terms of Use (see base model). Not an official Google
model. Abliterix manifest in `reproduce/` (verbatim from source weights dir).
