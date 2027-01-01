# Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3 — Basalt fork on RTX PRO 6000 Blackwell

![Muse-Glimmer-1.5-30B QAD8-BF16STE3 on RTX PRO 6000 Blackwell](banner.webp)

**Model card / HF repo:** https://huggingface.co/gsgun/Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3-Basalt

Blackfrost-Research `Muse-Glimmer-1.5-30B-DERISKED` re-encoded into the
**QAD8-BF16STE3** Basalt pack layout — quantization-aware-distilled NVFP4
weight caches over retained BF16 masters, straight-through-estimator (STE)
rounding, FP8 KV — served by the **Basalt fork** (`basalt-src-qad8`) on a
single **NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`)**, Windows 11 / WSL2,
with DFlash speculative drafting (`--spec 16`) and vision.

> **What QAD8-BF16STE3 is:** the third-generation STE re-encode of the derisked
> checkpoint's NVFP4 caches. The pack converter's E2M1 rounding is bit-exact
> STE (strict-`>` ties + divide-by-2 exponent scaling); the previous
> ties-even+reciprocal kernel measured **6.5x the KLD**. BF16 masters are
> retained in the pack; FP4 caches are hot-grid-only with per-`Mat` MXFP8
> dispatch in decode/prompt (no `BASALT_QAD8_MX8_TENSORS` profile).

## Pack geometry

| | |
|---|---|
| Pack file | `Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3.basalt` (48.0 GB on disk) |
| Layers / dims | 52 L, E 6656, 32 Q + 2 KV heads (hd 128), ff 19968 |
| Draft spec | DFlash 5x16 head, `--spec 16` window, batch-tapered in-engine |
| Context | 1,048,576-token pack / 393,216 served |
| KV | FP8 (`--kv int8`), pool 2,621,440 tokens elastic |
| GPU placement | 16.3 GiB weights placed on GPU; KV pool 18.21 GiB held from start, elastic to 33.26 GiB (4,718,592 positions @6.9 KiB); co-resident with MedGemma :8894, >=15 GiB free VRAM maintained |

## Quality gate (n=4136-prompt harness, vs STE fp16 reference)

| Arm | KLD | Top-1 match |
|---|---|---|
| STE reference (pre-pack) | 0.01897 | 0.935 |
| **This pack (QAD8-BF16STE3)** | **0.01916** | **0.9265** |

Raw: [`MEASURED/qad8-rule1-ste3-v3.json`](MEASURED/qad8-rule1-ste3-v3.json).

## Measured performance

GPU: 1x RTX PRO 6000 Blackwell Workstation 96 GiB, `sm_120`, driver 621.14.
**Sampler for every number: greedy, temperature unset (server default), the
repo's `legbench.py` harness, dedicated solo-GPU legs (residents stopped),
warm engine, prefix cache warm.** C1 = single stream; C12 = 12 concurrent
slots; prefill = 3929-token prompt, server-reported tok/s.

| Engine arm (fork commit) | 4k prefill tok/s | C1 tok/s | C12 med / agg tok/s | Draft acc |
|---|---|---|---|---|
| Baseline `e3f5ce4` | 14 468 | 197.5 | 49.7 / 501.4 | 0.147 |
| + P0 spec-taper OFF `e8ad414` | 14 689 | 197.1 | 55.5 / 545.8 | 0.158 |
| + P0 spec-taper ON `e8ad414` | 14 778 | **210.9** | 56.6 / 580.3 | 0.135 |
| + P1 fused SwiGLU+FP4 `ae680fc` | **15 391 / 15 011** (2 legs) | 205.8 / 192.9 | 40.7 / 427.8, 64.0 / 645.9 | 0.127 / 0.131 |

Headlines, same-harness A/B:

- **P0 batch-aware spec taper** (`BASALT_QAD8_SPEC_TAPER`, on by default):
  1-2 slots keep the full 16 draft window, 3-7 cap at 6, >=8 run one row a
  slot. C1 +6.8% vs baseline (210.9 vs 197.5) and the C12 per-slot spread
  tightens (48.6-65.6 vs 41.0-64.9 min/max across arms).
- **P1 fused SwiGLU+NVFP4 quantize** (prompt MLP): one pass computes
  silu(g)*u in shared memory and emits NVFP4 codes + scales directly — the
  fp32 `h` tensor never round-trips HBM. **Bitwise-identical** to the two-kernel
  path (parity binary in the fork, `fp4_dense_tma_test`: "bitwise
  swiglu_scaled+quantize's"). Prefill **+6.4% vs baseline** (15 391 vs
  14 468), +4.1% on top of P0.
- C1/C12 on the P1 legs sit inside the run-to-run noise band of P0 (the C12
  per-slot distribution on this engine is wide and bimodal across legs —
  treat single-leg C12 deltas under ~15% as noise; the P1 arms above are
  exactly that).

Every cell above is a full `legbench` leg (raw JSONs in
[`MEASURED/`](MEASURED/)); none are single-pass estimates. Decode-side
kernel study: the wgemm NVFP4 path already runs at the memory roof
(1.5-1.8 TB/s) for T=1..64, and an A4W4 decode down-leg measured *slower*
than the shipped bf16 path at T=16 (62 vs 47 us) — no decode epilogue change
shipped. Amax profile for any future static-scale work:
[`MEASURED/qad8-amax-profile.json`](MEASURED/qad8-amax-profile.json) (52x
top/bottom spread, layers 4/6/3/2/0 dominate).

## Deploy (orion, WSL2)

```bash
# fork binary: see AGENT-BUILD-NOTES.md for the build
git clone https://huggingface.co/gsgun/Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3-Basalt ~/models/basalt/qad8-hf
./start.sh          # PORT=8888 CONTEXT=393216 PARALLEL=12 — mirrors the prod systemd unit
```

Production runs as the systemd user unit `basalt-muse-glimmer`
(`ExecStart` in `AGENT-BUILD-NOTES.md`). The fork binary is required: the
stock release engine (v0.11.0 and v0.12.0 alike) lacks the qad8 hot-grid pack
path and fails at load. `--python <venv>/bin/python3` must be the LAST argument.

## KV pool sizing (different GPU, different pool)

The pack is KV-agnostic — the KV pool is a **runtime serve flag** (`--kv-pool`),
not a property of the pack. No new pack, re-encode, or HF upload is needed to
change it; set `KV_POOL` at server start and restart:

| `KV_POOL` | FP8 KV footprint |
|---|---|
| 2,621,440 | 18.21 GiB (production default, RTX PRO 6000 96 GiB) |
| 1,048,576 | 7.29 GiB (fits a 24 GiB GPU) |
| 524,288 | 3.65 GiB (small-GPU / low-parallelism) |
| 131,072 | 0.91 GiB (single-stream / smoke tests) |

`./scripts/size-kv-pool.sh [gpu]` computes the largest pool that fits the GPU's
free VRAM after a 17 GiB weights floor (16.3 GiB actual placement + margin) and
1.5 GiB serve reserve. It refuses when the pack doesn't fit at any pool size. Reducing `--max-context` and
`--max-running` (via `CONTEXT`/`PARALLEL`) is the other half of small-GPU
tuning — the pool alone doesn't cap how much a single request can hold.

## Files

- `AGENT-BUILD-NOTES.md` — machine contract, fork build, unit file, bench protocol, gates
- `start.sh` — env-default launcher mirroring the prod unit
- `scripts/size-kv-pool.sh` — compute a safe `--kv-pool` for your GPU
- `MEASURED/` — raw bench JSONs (legs, quality gate, amax profile)
- `LICENSE` / `NOTICE.md` — Apache-2.0; Blackfrost-Research + Basalt attributions

by GSGun — QAD8-BF16STE3 re-encode of Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED (Apache-2.0) · Basalt fork


## v0.12 Engine (2026-12-31)

**Engine commits:** `570c1a55` (hot-grid-only qad8 load, blk.N. selective MXFP8, per-mat decode & mx8_bufs) + `48948540` (adds optional static input_scale support in prompt.cpp; parity PASS, not yet in a shipped pack).

**Measured results (orion, RTX PRO 6000 Blackwell 96 GiB, sm_120):**

| Metric | Value |
|---|---|
| Hot-grid-only weights | 16.3 GiB (−25.5 GiB VRAM vs 41.8 GiB full) |
| Cold load | 140s (co-resident with MedGemma) |
| Pack S4 KLD / top-1 | 0.01916 / 0.9265 (n=4136) |
| C1 tok/s | 210.4 (+6.5%) |
| 4k prefill tok/s | 15758.3 (+8.9%) |
| C12 agg tok/s | 477.5 |
| DFlash tau | 0.541 |
| FP4 hot-grid vs MXFP8 masters seq-KLD | 0.00896 |
| kv int8 vs fp16 | 0.00141 (keep int8) |
| Selective MXFP8 (blk.4.,blk.6.) | WORSE at 0.01380 |

**Deploy:** `git clone` the LLMRecipes repo; see `AGENT-BUILD-NOTES.md` for the v0.12.0 fork build.

**Pending:** 300-step STE LoRA-QAT (`ste4`) training on orion in progress (~00:15 PST); will produce a future pack revision.
