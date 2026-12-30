# Quant de-risk gate — MedGemma-2-26B-A4B (2026-12-24)

## Build
- Source: pristine BF16 `~/models/medgemma-2-26B-A4B-it` (google/medgemma-2-26B-A4B-it), no abliteration edit. Config diff vs ablit: identical keys; only transformers_version + vision_config metadata differ; chat_template.jinja byte-identical.
- Quantized once: `--checkpoint ~/models/medgemma-2-26B-A4B-it --drafter ~/models/gemma-4-26B-A4B-it-assistant` (default gemma4 path: experts NVFP4, routers F32, lm_head/embed F8_E4M3 per-row scales, drafter embedded).
  - `--mlp-nvfp4` rejected: hidden 2816 not multiple of 256.
- Output: `~/models/basalt/MedGemma-2-26B-A4B-it-derisked-drafter.basalt` — 17.160 GiB, 10 sections, 767.2 s (18,425,227,569 bytes).
- Baseline SHA-256 job written to `~/medgemma-bf16-baseline.sha256` on orion (model-00001/00002.safetensors).

## Placement (orion, RTX PRO 6000 Blackwell sm_120, 96 GiB)
- served :8894 tmux `derisk-canary`, flags identical to resident: `--gpu 0 --kv fp8 --max-context 262144 --max-running 6 --vision dynamic --host 0.0.0.0 --port 8894`
- placed cuda0 14.6 GiB / ram 1.4 GiB (same spill as ablit pack), loaded 162.7 s, images=on.

## Paired gate (temp=0, greedy, same prompt suite)
| check | ablit :8892 | derisked :8894 |
|---|---|---|
| JSON/schema 25 prompts @256 tok | 24/25 96% | 23/25 92% |
| JSON/schema 25 prompts @512 tok | 23/25 92% | **25/25 100%** (median 139 out tok vs 261) |
| boundary prompts (8) refusals | 0% | 0% |
| coherence repetition (4) | 0% | 0% |
| errors | 0 | 0 |
| median request t | 0.64 s | 0.36 s |

Note: at 256-token budget 1-vs-2 failures were reasoning-prose verbosity, not schema corruption; at 512 both recover and derisked is cleaner/shorter.

## Verdict: PASS → PROMOTE-CANARY
- LiteLLM alias `class-clinical-canary` → `http://192.168.8.136:8894/v1` (model `MedGemma 2 26B A4B Derisked`) verified HTTP 200 in 0.45 s.
- Primary `class-clinical` remains ablit :8892 until canary soaks on real traffic.
- ΔKLD not measured (basalt has no saved-logit path); schema/boundary/coherence paired checks only.
- Artifacts: `/home/gsgun/derisk_gate_results.json`, `/home/gsgun/derisk_gate_json512.json`, `/home/gsgun/derisk_gate.log`.
