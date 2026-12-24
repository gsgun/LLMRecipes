# MedGemma-2 26B A4B Abliterated — Basalt NVFP4 (drafter) on RTX PRO 6000 Blackwell

![MedGemma-2 26B A4B Abliterated — Basalt NVFP4 on RTX PRO 6000 Blackwell](banner.webp)

Basalt v0.11.0 serving of `google/medgemma-2-26B-A4B-it` after Abliterix
abliteration, quantized to NVFP4 Basalt packs. Two packs are shipped:

| Pack | File | On-disk | GPU placed | RAM spill |
|---|---|---|---|---|
| Drafter (default, :8892) | `MedGemma-2-26B-A4B-it-abliterated-drafter.basalt` | 17.16 GiB | 14.6 GiB | 1.4 GiB experts |
| No-drafter (fallback, :8893) | `MedGemma-2-26B-A4B-it-abliterated.basalt` | 15.6 GiB | 14.2 GiB | 1.4 GiB experts |

HuggingFace: https://huggingface.co/gsgun/MedGemma-2-26B-A4B-it-abliterated-Basalt

## Measured performance

Sampler for every number below: **greedy, temperature=0** (llmprobe seed 42;
fallback probe temperature=0, no seed). GPU: 1× NVIDIA RTX PRO 6000 Blackwell
Workstation Edition 96 GiB, `sm_120` (compile `sm_120a`), driver 621.14,
600 W cap. Context 262144, `--kv fp8`, `--max-running 6`. The GPU was shared
with Glimmer resident (:8888) and ComfyUI (:8188) during measurement.

| Arm | Decode tok/s (server `predicted_per_second`) | Basis |
|---|---|---|
| No-drafter :8893 (images=off) | **257.8 median** (range 217.4–288.0, n=6) | Interleaved ABBA fallback probe, 3 clinical prompts × 2 reps, max_tokens=200 |
| Drafter :8892 | **384.2 median** (range 293.6–445.3, n=6) | Same probe; draft acceptance 714/1243 (57.5%, per-rep median 60.7%) |
| No-drafter :8893 | 251.6 median (n=6 slots) | cuda-xray `llmprobe` ABBA, 3 blocks, max_tokens=200 |
| Drafter :8892 | 303.2 median (n=6 slots) | Same `llmprobe` run — see methodology note |

The drafter is **+49%** over no-drafter on the fallback probe (median of 6),
and +20% on the llmprobe slots. Use the fallback probe as the headline number:
llmprobe's own gate **rejected** the run (`REJECTED_DRIFT`) — missing fresh
hardware telemetry on 12/12 slots (telemetry sampled on strix, GPU is on orion)
and baseline timing drift 13.8% within-round / 23.9% across rounds vs a 5%
gate, from the shared GPU. Output parity held on all 3 prompts.

Placement lever: `--kv-pool full` on a third instance (:8894) did **not** move
the 1.4 GiB RAM-expert spill to GPU — identical
`placed cuda0 14.2GiB / loaded 15.6GiB cuda0=14.2GiB ram=1.4GiB` as `--kv-pool on`.
`--kv-pool full` only pre-allocates KV (engine log: "9.36 GiB of KV held from
start, never trimmed"; KV pool 13.55 GiB). Expert placement is decided by the
weight allocator (`auto ram-experts=0.0GB pool=7`), independent of `--kv-pool`.

60 s load on :8894 (2 concurrent workers, max_tokens=512): median
SM 2782 MHz / 417 W / 57.5 °C, max 2790 MHz / 430.9 W / 64.4 °C,
GPU util median 94.5%, memory free ~13.8 GiB (82.8 GiB used incl. residents).

*Methodology footnote: decode tok/s is the server-reported
`timings.predicted_per_second` (generation only, excludes prompt prefill);
wall-clock tok/s medians were 251.3 (no-drafter) and 359.9 (drafter). One
warmup per arm. Load ~100–150 MB/s, ~135–183 s. Prior resident this replaced:
SGLang `medgemma2-26b-nvfp4` on :8890 at 131K context (no tok/s re-measured
in this pass).*

## Launch

Default (drafter, :8892):

```bash
./start.sh          # PORT=8892 CONTEXT=262144 PARALLEL=6 PACK=drafter
```

Fallback (no-drafter, vision off, :8893):

```bash
PACK=plain PORT=8893 ./start.sh
```

Required server flags (drafter): `--gpu 0 --kv fp8 --max-context 262144
--max-running 6 --vision dynamic --host 0.0.0.0 --port 8892`.
LAN access on Windows/WSL2 needs a `netsh interface portproxy` entry plus a
Windows firewall inbound rule for the port (see `AGENT-BUILD-NOTES.md` —
without the firewall rule, LAN requests hang even though localhost works).

## Files

- `AGENT-BUILD-NOTES.md` — machine contract, pack SHA256s, systemd unit, gates
- `start.sh` — env-default launcher (`PORT`, `CONTEXT`, `PARALLEL`, `PACK`)
- `reproduce/` — Abliterix manifest copied verbatim from the source weights dir
- `LICENSE` / `NOTICE.md` — Apache-2.0 docs; HAI-DEF + tool attributions

by GSGun — derived from google/medgemma-2-26B-A4B-it weights (HAI-DEF) · docs Apache-2.0
