# LLMRecipes

Working recipes for serving large models on hardware that wasn't the vendor's target. Every entry here has been **built and benchmarked on real hardware**, with the measured numbers and the porting patches recorded alongside it.

## Recipes

| Recipe | Target hardware | Ported from | Status |
|---|---|---|---|
| [`qwen4-35b-fp8-rtx-pro-6000/`](qwen4-35b-fp8-rtx-pro-6000/) | 1× NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`), Windows 11 / WSL2 | [MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark) (`sm_121`) | deployed as resident, benchmarked |
| [`muse-glimmer-1.5-derisked-nvfp4-rtx-spark/`](muse-glimmer-1.5-derisked-nvfp4-rtx-spark/) | 1× NVIDIA RTX Spark N1X (GB10, `sm_121`), Windows 11 / WSL2 ARM64 | [MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark](https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark) (`sm_121`) | deployed on rtx, NVFP4 + DFlash-2 + vision |
| [`muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000/`](muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000/) | 1× NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`), Windows 11 / WSL2 | [Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED](https://huggingface.co/Blackfrost-Research) QAD8-BF16STE3 re-encode, Basalt fork | production resident :8888, 4k prefill 15 391 tok/s (+6.4% vs fork baseline), bitwise kernel parity |
| [`medgemma2-26b-lowkl-nvfp4-rtx-pro-6000/`](medgemma2-26b-lowkl-nvfp4-rtx-pro-6000/) | 1× NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`), Windows 11 / WSL2 | `google/medgemma-2-26B-A4B-it` (HAI-DEF), rebuilt post-abliteration | deployed as resident, clinical gate 3/3 |
| [`medgemma2-26b-a4b-ablit-basalt-rtx-pro-6000/`](medgemma2-26b-a4b-ablit-basalt-rtx-pro-6000/) | 1× NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`), Windows 11 / WSL2 | `google/medgemma-2-26B-A4B-it` (HAI-DEF), abliterated + NVFP4 Basalt, drafter pack | deployed as resident :8892, greedy 384 tok/s (drafter) vs 258 tok/s (no-drafter), measured |
| [`medgemma2-26b-a4b-derisked-basalt-rtx-pro-6000/`](medgemma2-26b-a4b-derisked-basalt-rtx-pro-6000/) | 1× NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`), Windows 11 / WSL2 | `google/medgemma-2-26B-A4B-it` (HAI-DEF), **pristine BF16, no abliteration** + NVFP4 Basalt, drafter pack | deployed as resident :8894 (sole MedGemma), greedy 410 tok/s, JSON 25/25 @512, gate PASS |
| [`qwen38-27b-2x-dgx-spark-tp2/`](qwen38-27b-2x-dgx-spark-tp2/) | 2× NVIDIA DGX Spark (GB10, 200 GbE ConnectX-7 RoCEv2, TP=2) | [gsgun/Qwen3.8-27B-DGX-Spark-TensorFold](https://github.com/gsgun/Qwen3.8-27B-DGX-Spark-TensorFold) (own build) | **RETIRED 2026-12-30** — no longer resident; kept for reference |
| [`nemochonk-flash-422b-exl3-3.0bpw-2x-dgx-spark-tp2/`](nemochonk-flash-422b-exl3-3.0bpw-2x-dgx-spark-tp2/) | 2× NVIDIA DGX Spark (GB10, sm_121a, CUDA 13.0, TP=2) | Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw (EXL3) on cglab-public/warpgrid v0.10.2 | **UNVERIFIED** — deployment status uncertain as of 2026-12-30; no live confirmation |
| [`medgemma2-26b-nvfp4-rtx-pro-6000/`](medgemma2-26b-nvfp4-rtx-pro-6000/) | 1× NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`), Windows 11 / WSL2 | `google/medgemma-2-26B-A4B-it` (HAI-DEF), abliterated NVFP4, SGLang | **RETIRED 2026-12-30** — superseded by derisked Basalt :8894; do not launch |
| [`orion-dual-resident-cyberfrost-medgemma2/`](orion-dual-resident-cyberfrost-medgemma2/) | 1× NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`), Windows 11 / WSL2 | Cyber-Frost-35B-FP8 (TensorFold) + MedGemma-2-26B-A4B NVFP4 (SGLang) co-resident | dual-resident launch commands only; superseded by sole-resident :8888 / :8894 split |

## Why these live here

Both are cases where the vendor/upstream target and the hardware actually available differ, and the work was in closing that gap:

- **`qwen4-35b-fp8-rtx-pro-6000`** — an `sm_121`-only recipe (DGX Spark) that had to be rebuilt for `sm_120` (RTX PRO 6000) and served from a Windows/WSL2 host whose Docker Desktop file sharing was dead. The porting patches are in the tree; the measured A/B against the previous resident is in `MEASURED/`.
- **`qwen38-27b-2x-dgx-spark-tp2`** — a 27B model split across two Sparks over a direct RoCEv2 link: 8-bit affine weights, a hand-built fused W8A16 CUDA kernel, rank-replicated DFlash2 drafting (zero drafter collectives), and a 1M-token pooled FP8 KV cache with a 16 GiB pinned prefix store. Nine-engine patch stack, benchmark battery, and scorecards included.

## How these are produced

Each recipe is a fork of the upstream vendor recipe with the minimum set of patches needed to build and serve on the target GPU, plus a measurement record:

- **Port patches** are kept as real commits with the failure each one fixes in the message (the error text, not a summary).
- **Benchmarks** are measured on the target box with the recipe's own harness, warmups discarded, and recorded as raw JSON so numbers are auditable.
- **Reachability and promotion** are proven with a real chat completion from a second machine, not a health endpoint alone.

## Notes on measurement

Numbers in these repos are single-node, single-GPU, same-harness A/B runs. They are useful for choosing a resident engine for a given workload shape; they are not comparable across recipes unless the harness and prompt set match.

## License

Recipe content retains its upstream license (Apache-2.0 for the TensorFold recipes). Each recipe directory carries its own `LICENSE` and `NOTICE`.
