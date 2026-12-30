# MedGemma-2 26B A4B Derisked — Basalt NVFP4 (drafter) on RTX PRO 6000 Blackwell

![MedGemma-2 26B A4B Derisked Basalt NVFP4 on RTX PRO 6000 Blackwell](banner.webp)


Basalt v0.11.0 serving of `google/medgemma-2-26B-A4B-it`, quantized **once**
from pristine BF16 with **no abliteration edit**. Drafter (gemma-4-26B-A4B-it-
assistant) embedded. This is the de-risked counterpart of the ablit pack:
same NVFP4 drafter layout, no steering edit.

| Pack | File | On-disk | GPU placed | RAM spill |
|---|---|---|---|---|
| Drafter (:8894) | `MedGemma-2-26B-A4B-it-derisked-drafter.basalt` | 18,425,227,569 B (17.16 GiB) | 14.6 GiB | 1.4 GiB experts |

HuggingFace: https://huggingface.co/gsgun/MedGemma-2-26B-A4B-it-derisked-drafter-Basalt

## Measured performance

Sampler: **greedy, temperature=0**, shared GPU with Glimmer resident (:8888)
and ComfyUI (:8188). Context 262144, `--kv fp8`, `--max-running 6`. Paired
sequential-leg A/B vs the ablit drafter pack (one instance loaded at a time).

| Arm | Decode tok/s (server `predicted_per_second`) | Draft acceptance | JSON @512 (25 prompts) |
|---|---|---|---|
| **Derisked :8894** | **410.0 median** (range 193.2–669.7) | 55.4% (2113/3814) | **25/25 (100%)**, median out 139 tok |
| Ablit :8892 | 422.0 median | 60.6% | 23/25 (92%), median out 261 tok |

De-risk gate (temp=0, paired): derisked 0% boundary refusals, 0% coherence
repetition, 0 errors, median request t 0.36 s vs 0.64 s ablit. JSON/schema @256
tok: derisked 23/25 vs ablit 24/25 (both recover at 512). Verdict:
**PASS → PROMOTE-CANARY**, then promoted to sole MedGemma resident
(`class-clinical`). ΔKLD not measured (Basalt has no saved-logit path).

Placement lever: `--kv-pool full` did **not** move the 1.4 GiB RAM-expert spill
to GPU — identical `placed cuda0 14.6 GiB / ram 1.4 GiB` as `--kv-pool on`.
`--kv-pool full` only pre-allocates KV (engine log: "9.36 GiB of KV held from
start, never trimmed"). Default `--kv-pool on` (elastic) is recommended.

Load ~162.7 s. Prior resident this replaced: SGLang `medgemma2-26b-nvfp4` on
:8890 (131K context).

## Launch

```bash
./start.sh          # PORT=8894 CONTEXT=262144 PARALLEL=6 PACK=drafter
```

Required server flags (drafter): `--gpu 0 --kv fp8 --max-context 262144
--max-running 6 --vision dynamic --host 0.0.0.0 --port 8894`.
LAN access on Windows/WSL2 needs a `netsh interface portproxy` entry plus a
Windows firewall inbound rule for the port (see `AGENT-BUILD-NOTES.md` —
without the firewall rule, LAN requests hang even though localhost works).

## Files

- `AGENT-BUILD-NOTES.md` — machine contract, pack SHA256, systemd unit, gates
- `start.sh` — env-default launcher (`PORT`, `CONTEXT`, `PARALLEL`, `PACK`)
- `reproduce/` — build manifest, source-shard SHA256s, pack SHA256SUMS
- `LICENSE` / `NOTICE.md` — Apache-2.0 docs; HAI-DEF + tool attributions

by GSGun — derived from google/medgemma-2-26B-A4B-it weights (HAI-DEF) · docs Apache-2.0
