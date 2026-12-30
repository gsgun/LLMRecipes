# Agent build notes — MedGemma-2 26B A4B NVFP4 (SGLang)

Machine contract distilled verbatim from `README.md`. Superseded by
`medgemma2-26b-lowkl-nvfp4-rtx-pro-6000` and the Basalt packs; retained for
reference.

- **Target:** Orion, NVIDIA RTX PRO 6000 Blackwell (`sm_120`), 96 GB, Windows 11 / WSL2 Docker Desktop.
- **Engine:** SGLang (`lmsysorg/sglang:qwen4`) — NOT TensorFold.
- **Port:** `8890` (`-p 8890:8890`, never `--network host` on WSL2 Docker Desktop).
- **Weights:** staged in named Docker volume `medgemma2_nvfp4` (`-v medgemma2_nvfp4:/data:ro`), never Windows `/mnt/*` bind mounts.
- **Launch flags (exact):** `--model-path /data --served-model-name MedGemma-2-26B-NVFP4 --host 0.0.0.0 --port 8890 --context-length 131072 --max-running-requests 4 --mem-fraction-static 0.50 --moe-runner-backend flashinfer_cutlass --trust-remote-code`. `--restart unless-stopped`, `--gpus all --ipc host`.
- **Health gate:** `GET http://<host>:8890/health` → HTTP 200 (allow ~180 s cold boot).
- **Smoke gate:** `POST http://<host>:8890/v1/chat/completions` (`model=MedGemma-2-26B-NVFP4`, `max_tokens=32`) → non-empty content.

## Failure → fix

| Failure | Fix |
|---|---|
| `tensorfold-native` refuses Gemma4 MoE (`GemmaMoeNotServed`) / rejects `--kv-cache fp8` for Gemma4 | Use SGLang |
| SGLang `marlin` MoE runner: `AssertionError: Only gated SiLU/SiTU is supported, got gelu` | `--moe-runner-backend flashinfer_cutlass` (mandatory) |
| `--kv-cache-dtype fp8_e4m3` without calibration scales corrupts KV | Native BF16 KV cache; never pass fp8 KV dtype |
| Container unreachable from LAN | Publish `-p 8890:8890`; never `--network host` |
| Weights on Windows bind mount fail | Named volume `medgemma2_nvfp4` |

## Co-location note

At `--mem-fraction-static 0.50` co-located with Cyber-Frost `384K × 6`:
combined GPU VRAM `80,234 / 97,887 MiB` (16.3 GiB free). See
`orion-dual-resident-cyberfrost-medgemma2/` for the dual-resident launch.
