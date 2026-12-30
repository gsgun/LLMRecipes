# Reproducibility manifest — MedGemma-2 26B A4B Derisked (Basalt NVFP4 drafter)

This pack was produced by quantizing **pristine BF16** `google/medgemma-2-26B-A4B-it`
**once** into a Basalt NVFP4 drafter pack. No abliteration, LoRA, or weight edit of
any kind was applied. Drafter: `gemma-4-26B-A4B-it-assistant` (embedded).

- `reproduce.json` — build config, environment, source-shard SHA256s, output SHA256,
  placement, serve flags, and the paired de-risk gate results.
- `SHA256SUMS` — checksum of the exported pack (verify with
  `sha256sum -c SHA256SUMS`).

## How to reproduce

```bash
# Basalt v0.11.0 converter (vision-tower gate patched)
python ~/basalt-src/tools/convert/checkpoint_gemma4.py \
  --checkpoint ~/models/medgemma-2-26B-A4B-it \
  --drafter ~/models/gemma-4-26B-A4B-it-assistant
```

Build took 767.2 s and produced 10 sections (17.16 GiB). `--mlp-nvfp4` is rejected
(hidden 2816 not a multiple of 256).

## Key facts

| Field | Value |
| :---- | :---- |
| Base model | `google/medgemma-2-26B-A4B-it` (pristine BF16) |
| Base revision | None (local path) |
| Edit applied | None (no abliteration / LoRA) |
| Quant | NVFP4 experts, F32 routers, F8_E4M3 lm_head/embed per-row scales, drafter embedded |
| Output | `MedGemma-2-26B-A4B-it-derisked-drafter.basalt` — 18,425,227,569 bytes |
| Output SHA256 | `7fcbfc9a492060052d44cd30ea372d943ee858bde03714a0e773ebe518849617` |
| GPU / driver | RTX PRO 6000 Blackwell, sm_120, driver 621.14 |
| Engine | Basalt v0.11.0 |

## De-risk gate (paired, temp=0)

| check | derisked :8894 | ablit :8892 |
|---|---|---|
| JSON/schema 25 prompts @256 tok | 23/25 (92%) | 24/25 (96%) |
| JSON/schema 25 prompts @512 tok | **25/25 (100%)** | 23/25 (92%) |
| boundary refusals | 0% | 0% |
| coherence repetition | 0% | 0% |
| median request t | 0.36 s | 0.64 s |

Verdict: **PASS → PROMOTE-CANAR**Y. ΔKLD not measured (Basalt has no saved-logit path).
