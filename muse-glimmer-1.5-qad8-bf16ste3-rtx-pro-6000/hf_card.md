---
license: apache-2.0
base_model: Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED
base_model_relation: quantized
library_name: basalt
tags:
- muse-glimmer
- basalt
- nvfp4
- qad8
- bf16ste3
- rtx-pro-6000
- sm_120
- vision
- dflash
language: en
pipeline_tag: text-generation
---

# Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3 (Basalt pack)

![Muse-Glimmer-1.5-30B QAD8-BF16STE3 on RTX PRO 6000 Blackwell](https://github.com/gsgun/LLMRecipes/raw/main/muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000/banner.webp)

Blackfrost-Research `Muse-Glimmer-1.5-30B-DERISKED` re-encoded into the
**QAD8-BF16STE3** Basalt pack layout: quantization-aware-distilled NVFP4
weight caches over retained BF16 masters, straight-through-estimator (STE)
rounding, FP8 KV — served by the **Basalt fork** on a single **NVIDIA RTX PRO
6000 Blackwell 96 GB (`sm_120`)**, Windows 11 / WSL2, with DFlash speculative
drafting (`--spec 16`) and vision.

> The pack converter's E2M1 rounding is bit-exact STE (strict-`>` ties +
> divide-by-2 exponent scaling). The previous ties-even + reciprocal kernel
> measured **6.5× the KLD**. This release is the third-generation STE
> re-encode; BF16 masters are retained in the pack.

## Pack

| | |
|---|---|
| File | `Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3.basalt` — 48,032,423,764 bytes (dual-section: MXFP8 master + NVFP4 FP4 cache + drafter/vision) |
| Layers / dims | 52 L, E 6656, 32 Q + 2 KV heads (hd 128), ff 19968 |
| Draft spec | DFlash 5×16 head, `--spec 16` window, batch-tapered in-engine (P0) |
| Context | 1,048,576-token pack / 393,216 served |
| KV | FP8 (`--kv int8`), pool 2,621,440 tokens elastic |
| GPU placement | 16.3 GiB weights placed on GPU; KV pool 18.21 GiB held from start, elastic to 33.26 GiB (4,718,592 positions @6.9 KiB) |
| Engine | Basalt fork (v0.11.0 basis, `ae680fc` P1; resident binary md5 `0d1aeb19…`). The v0.12.0 rebase (`basalt-src-qad8-v012`, `03fb4703`) bench-tested but was **rolled back** for an output-quality regression. Stock v0.11.0/v0.12.0 release binaries cannot load this pack. |

## Quality gate (n=4136-prompt harness, vs STE fp16 reference)

| Arm | KLD | Top-1 match |
|---|---|---|
| STE reference (pre-pack) | 0.01897 | 0.935 |
| **This pack** | **0.01916** | **0.9265** |

## Measured performance (RTX PRO 6000 Blackwell, solo-GPU legs, greedy, `legbench.py`)

| Engine arm (fork commit) | 4k prefill tok/s | C1 tok/s | C12 med / agg tok/s | Draft acc |
|---|---|---|---|---|
| Baseline `e3f5ce4` | 14 468 | 197.5 | 49.7 / 501.4 | 0.147 |
| + P0 spec-taper OFF `e8ad414` | 14 689 | 197.1 | 55.5 / 545.8 | 0.158 |
| + P0 spec-taper ON `e8ad414` | 14 778 | **210.9** | 56.6 / 580.3 | 0.135 |
| + P1 fused SwiGLU+FP4 `ae680fc` | 15 391 / 15 011 (2 legs) | 205.8 / 192.9 | 40.7 / 427.8, 64.0 / 645.9 | 0.127 / 0.131 |
| v0.12.0 rebase `03fb4703` (rolled back — output regression) | 16 531.7 | 326.6 | 83.8 / 739.8 | 0.298 |

- **P0 batch-aware spec taper** (on by default): 1–2 slots keep the full 16
  draft window, 3–7 cap at 6, ≥8 run one row a slot. C1 +6.8% vs baseline.
- **P1 fused SwiGLU+NVFP4 quantize** (prompt MLP): bitwise-identical to the
  two-kernel path (parity binary in the fork). Prefill **+6.4% vs baseline**.
- C1/C12 on P1 legs sit inside the run-to-run noise band of P0; C12 per-slot
  deltas under ~15% are noise on this engine.

Raw bench JSONs, quality gate, and amax profile:
https://github.com/gsgun/LLMRecipes/tree/main/muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000

## Deploy

```bash
git clone https://github.com/gsgun/LLMRecipes.git
cd LLMRecipes/muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000
./start.sh    # needs the basalt fork binary; mirrors the prod systemd unit
```

## KV pool sizing

The pack is **KV-agnostic** — the KV pool is a runtime serve flag (`--kv-pool`),
not a pack property. No new pack, re-encode, or upload is needed to change it;
set `KV_POOL` at server start and restart:

| `KV_POOL` | FP8 KV footprint |
|---|---|
| 2,621,440 | 18.21 GiB (production default, RTX PRO 6000 96 GiB) |
| 1,048,576 | 7.29 GiB (fits a 24 GiB GPU) |
| 524,288 | 3.65 GiB (small-GPU / low-parallelism) |
| 131,072 | 0.91 GiB (single-stream / smoke tests) |

`./scripts/size-kv-pool.sh [gpu]` computes the largest pool that fits the GPU's
free VRAM after a 17 GiB weights floor (16.3 GiB actual placement + margin) and
1.5 GiB serve reserve. Reducing `--max-context` / `--max-running` (via
`CONTEXT` / `PARALLEL`) is the other half of small-GPU tuning.

Full machine contract, fork build, and bench protocol:
[`AGENT-BUILD-NOTES.md`](https://github.com/gsgun/LLMRecipes/blob/main/muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000/AGENT-BUILD-NOTES.md).

by GSGun — QAD8-BF16STE3 re-encode of Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED (Apache-2.0) · Basalt fork
