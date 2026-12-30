# Agent build notes — Dual-Resident Orion (Cyber-Frost-35B-FP8 + MedGemma-2-26B-NVFP4)

Machine contract distilled verbatim from `README.md`. Superseded by the
sole-resident split (`:8888` Cyber-Frost, `:8894` MedGemma derisked).

- **Target:** Orion, NVIDIA RTX PRO 6000 Blackwell (`sm_120`), 96 GB, Windows 11 / WSL2 Docker Desktop.
- **Two residents on one GPU:**
  1. Cyber-Frost-35B-FP8 (Qwen4-35B-A3B FP8, no-loop, built-in MTP) — TensorFold (`tensorfold:source`), `:8888`, context `393216`, ×6 parallel, FP8 KV, ~40.6 GB.
  2. MedGemma-2-26B-A4B-it abliterated NVFP4 (`gemma4_vision`) — SGLang (`lmsysorg/sglang:qwen4`), `:8890`, context `131072`, ×4, BF16 KV, `--mem-fraction-static 0.50` (~49–54 GB).
- **Volumes:** `tfdata` (Cyber-Frost snapshot `dd99f578ab0e88d2e55eed13ee297dd5662b9953`) and `medgemma2_nvfp4` — named Docker volumes only, never Windows `/mnt/*` bind mounts.
- **Ports:** publish `-p <host>:<container>`; never `--network host` (binds inside the Docker Desktop VM netns, unreachable from LAN).
- **Launch flags (exact):** see `start.sh` / README launch sections.
- **Routing (historical):** LiteLLM `:4000` `medgemma-2-26b` / `class-clinical` (fallback `qwen4-35b-a3b → deepseek-v4.1-flash`), vela3 `is_clinical >= 0.5` (≤120k tokens) → `class-clinical`.

## Failure → fix

| Failure | Fix |
|---|---|
| `tensorfold-native` rejects Gemma4 MoE (`GemmaMoeNotServed`) / rejects `--kv-cache fp8` for Gemma4 | Serve MedGemma with SGLang |
| SGLang `marlin` MoE runner: `Only gated SiLU/SiTU is supported, got gelu` | `--moe-runner-backend flashinfer_cutlass` |
| Uncalibrated FP8 KV corrupts Gemma4 output | Native BF16 KV for MedGemma |
| `--mem-fraction-static 0.40` leaves only ~1.1 GB free | `0.50` leaves ~5–6 GB free for prefill spikes |
| Container unreachable from LAN | `-p` publish; never `--network host` |
