# Dual-Resident RTX PRO 6000 Blackwell (96 GB): Cyber-Frost-35B-FP8 + MedGemma-2-26B-NVFP4

![Dual-Resident Orion Cyber-Frost + MedGemma-2](banner.webp)


Co-locates two production models simultaneously on a single **NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB VRAM)** under Windows 11 + WSL2 Docker Desktop:

| Role | Model | Engine | Port | Context / Concurrency | KV Cache | VRAM |
|---|---|---|---|---|---|---|
| General / Code / Deep | `Cyber-Frost-35B-FP8` (Qwen4-35B-A3B FP8, no-loop, built-in MTP) | TensorFold (`tensorfold:source`) | `:8888` | **384k (`393216`) × 6** | FP8 (`--kv-cache fp8`) | ~40.6 GB |
| Clinical / Vision | `MedGemma-2-26B-A4B-it-abliterated-NVFP4` (`Gemma4ForConditionalGeneration`, `gemma4_vision`) | SGLang (`lmsysorg/sglang:qwen4`) | `:8890` | **128k (`131072`) × 4** | BF16 (native — uncalibrated FP8 KV corrupts Gemma4) | ~49–54 GB (`--mem-fraction-static 0.50`) |

---

## Launch Commands (WSL2 Ubuntu-24.04)

> **WSL2 Docker Desktop note:** Always publish ports with `-p <host>:<container>` (never `--network host`, which binds inside the Docker Desktop VM netns and is unreachable from LAN) and stage weights in named Docker volumes (`tfdata`, `medgemma2_nvfp4`) rather than Windows `/mnt/*` bind mounts.

### 1. Cyber-Frost-35B-FP8 (`:8888`, 384k × 6, TensorFold)
```bash
sudo docker run -d --name qwen4-35b-a3b-fp8 --gpus all --ipc host \
  -p 8888:8888 --restart unless-stopped \
  -v tfdata:/data:ro \
  --entrypoint /opt/tensorfold/native/bin/tensorfold-native tensorfold:source \
  serve /data/snapshots/dd99f578ab0e88d2e55eed13ee297dd5662b9953 \
  --name Cyber-Frost-35B-FP8 --host 0.0.0.0 --port 8888 \
  --context 393216 --kv-cache fp8 --parallel 6 --max-tokens 8192 \
  --temperature 0.6 --top-p 0.95 --top-k 20 --backend cuda --thinking
```

### 2. MedGemma-2-26B-A4B NVFP4 (`:8890`, 128k × 4, SGLang)
```bash
sudo docker run -d --name medgemma2-26b-nvfp4 --gpus all --ipc host \
  -p 8890:8890 --restart unless-stopped \
  -v medgemma2_nvfp4:/data:ro \
  lmsysorg/sglang:qwen4 \
  python3 -m sglang.launch_server \
  --model-path /data \
  --served-model-name MedGemma-2-26B-NVFP4 \
  --host 0.0.0.0 --port 8890 \
  --context-length 131072 \
  --max-running-requests 4 \
  --mem-fraction-static 0.50 \
  --moe-runner-backend flashinfer_cutlass \
  --trust-remote-code
```

---

## Key Gotchas & Tuning Notes

- **Why SGLang instead of TensorFold for MedGemma-2-26B-A4B:** `tensorfold-native` currently rejects Gemma4 MoE (`GemmaMoeNotServed`) and rejects `--kv-cache fp8` for the Gemma4 CUDA family.
- **Why `--moe-runner-backend flashinfer_cutlass` is required:** Gemma4 MoE uses GeGLU (`gelu`); SGLang's default `marlin` MoE runner asserts `Only gated SiLU/SiTU is supported, got gelu`. `flashinfer_cutlass` runs native Blackwell NVFP4 MoE with GeGLU cleanly.
- **VRAM headroom:** `--mem-fraction-static 0.50` reserves ~33.6 GB static pool for MedGemma alongside Cyber-Frost's ~40.6 GB, leaving ~5–6 GB free on the 96 GB card for peak prefill spikes (`0.40` works too but leaves only ~1.1 GB free).
- **Speculative decoding / MTP:** `MedGemma-2-26B-A4B` has no built-in MTP heads; Cyber-Frost-35B-FP8 uses its built-in MTP (~59.7% accept).
- **Routing integration:** Wired into LiteLLM (`:4000`) as `medgemma-2-26b` and `class-clinical` (fallback `→ qwen4-35b-a3b → deepseek-v4.1-flash`) with `vela3` auto-routing `is_clinical >= 0.5` (≤120k tokens) to `class-clinical`.
