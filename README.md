# LLMRecipes — recipe index

Working recipes for serving large models on hardware that wasn't the vendor's target. Every entry has been **built and benchmarked on real hardware**, with the measured numbers and the porting patches recorded alongside it.

Each recipe now lives in its **own repo** so it can be cloned, forked and starred on its own. This repo is the index plus the shared tooling.

## Recipes

| Recipe repo | Target hardware | Notes | Status |
|---|---|---|---|
| [`medgemma2-26b-a4b-ablit-basalt-rtx-pro-6000`](https://github.com/gsgun/medgemma2-26b-a4b-ablit-basalt-rtx-pro-6000) | 1× RTX PRO 6000 Blackwell 96 GB (`sm_120`) | Abliterated + NVFP4 Basalt, drafter pack | deployed :8892, greedy 384 tok/s (drafter) vs 258 tok/s (no-drafter) |
| [`medgemma2-26b-a4b-derisked-basalt-rtx-pro-6000`](https://github.com/gsgun/medgemma2-26b-a4b-derisked-basalt-rtx-pro-6000) | 1× RTX PRO 6000 Blackwell 96 GB (`sm_120`) | **Pristine BF16, no abliteration** + NVFP4 Basalt, drafter pack | deployed :8894 (sole MedGemma), greedy 410 tok/s, JSON 25/25 @512, gate PASS |
| [`medgemma2-26b-lowkl-nvfp4-rtx-pro-6000`](https://github.com/gsgun/medgemma2-26b-lowkl-nvfp4-rtx-pro-6000) | 1× RTX PRO 6000 Blackwell 96 GB (`sm_120`) | Abliterated low-KL NVFP4 | deployed, clinical gate 3/3 |
| [`medgemma2-26b-nvfp4-rtx-pro-6000`](https://github.com/gsgun/medgemma2-26b-nvfp4-rtx-pro-6000) | 1× RTX PRO 6000 Blackwell 96 GB (`sm_120`) | Abliterated NVFP4, SGLang | **RETIRED 2026-12-30** — superseded by derisked Basalt :8894 |
| [`muse-glimmer-1.5-derisked-nvfp4-rtx-spark`](https://github.com/gsgun/muse-glimmer-1.5-derisked-nvfp4-rtx-spark) | 1× RTX Spark N1X (GB10, `sm_121`) | Blackfrost DERISKED NVFP4 + DFlash-2 + vision | deployed on rtx |
| [`muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000`](https://github.com/gsgun/muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000) | 1× RTX PRO 6000 Blackwell 96 GB (`sm_120`) | QAD8-BF16STE3/STE4 Basalt fork (both packs in HF parent repo `gsgun/Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3-Basalt`; requants consolidated there; v2 input_scale pack pending) | production resident :8888, 4k prefill 16032 tok/s (+6.6%), bitwise kernel parity |
| [`nemochonk-flash-422b-exl3-3.0bpw-2x-dgx-spark-tp2`](https://github.com/gsgun/nemochonk-flash-422b-exl3-3.0bpw-2x-dgx-spark-tp2) | 2× DGX Spark (GB10, sm_121a, TP=2) | NemoChonk-Flash-422B EXL3 3.0bpw, warpgrid v0.10.2 | **UNVERIFIED** — deployment status uncertain (2026-12-30) |
| [`orion-dual-resident-cyberfrost-medgemma2`](https://github.com/gsgun/orion-dual-resident-cyberfrost-medgemma2) | 1× RTX PRO 6000 Blackwell 96 GB (`sm_120`) | Cyber-Frost-35B-FP8 (TensorFold) + MedGemma-2-26B NVFP4 (SGLang) co-resident | dual-resident launch commands only; superseded by sole-resident split |
| [`qwen38-27b-2x-dgx-spark-tp2`](https://github.com/gsgun/qwen38-27b-2x-dgx-spark-tp2) | 2× DGX Spark (GB10, 200 GbE RoCEv2, TP=2) | W8A16 kernel, 1M pooled FP8 KV cache, pinned prefix store | **RETIRED 2026-12-30** — kept for reference |
| [`qwen4-35b-fp8-rtx-pro-6000`](https://github.com/gsgun/qwen4-35b-fp8-rtx-pro-6000) | 1× RTX PRO 6000 Blackwell 96 GB (`sm_120`) | Ported from MiaAI-Lab DGX Spark recipe; 384K ctx / 8 streams | deployed as resident, benchmarked |

## Shared tooling

Banner generation lives here and is used by every recipe repo:

- `tools/banner_v2_composite.py` — compositor for the v2 ComfyUI photographic background pipeline
- `tools/banner_gen.py` — v1 gradient generator (fallback only)

## How these are produced

Each recipe is a fork of the upstream vendor recipe with the minimum set of patches needed to build and serve on the target GPU, plus a measurement record:

- **Port patches** are kept as real commits with the failure each one fixes in the message (the error text, not a summary).
- **Benchmarks** are measured on the target box with the recipe's own harness, warmups discarded, and recorded as raw JSON so numbers are auditable.
- **Reachability and promotion** are proven with a real chat completion from a second machine, not a health endpoint alone.
- **Every recipe repo carries** `AGENT-BUILD-NOTES.md` (machine contract: GPU arch, snapshot hashes, paths, exact docker flag forms, launch gates), `MEASURED/` raw artifacts with provenance, and its own `LICENSE` + `NOTICE.md`.

## Notes on measurement

Numbers are single-node, single-GPU, same-harness A/B runs. They are useful for choosing a resident engine for a given workload shape; they are not comparable across recipes unless the harness and prompt set match. The sampler is always named alongside each tok/s figure.

## License

Recipe content retains its upstream license (Apache-2.0 for the TensorFold recipes). Each recipe repo carries its own `LICENSE` and `NOTICE`.
