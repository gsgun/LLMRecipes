# Agent Build Notes — Muse-Glimmer-1.5-DERISKED-NVFP4 on rtx

## What was built

- **Engine:** patched TensorFold (`ashhart/TensorFold @ 7436b454` +
  `0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch`), native aarch64 build.
  The patch adds the `muse_glimmer_nvfp4` CUDA family (NVFP4 FFN via
  `zig/kernels/cuda/muse_glimmer.cu`, sm_121a) + DFlash-2 support.
- **Checkpoint:** `Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4`
  (6 safetensors shards, ~23.6 GB), DWM-derisked + ModelOpt 0.48.0 mixed
  precision (FP8 attn + NVFP4 MLP).
- **Drafter:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (DFlash-2).
- **Host:** rtx (GSGun-RTX, RTX Spark N1X, sm_121, ARM64 WSL2 Ubuntu 24.04).

## Build steps (reproducible)

1. Clone Mia's recipe: `git clone https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark`
2. Set `scripts/local.sh`: `DERISKED=1`, `RUNTIME=native`, `SM=121`,
   `MODEL_DIR=/root/models/Muse-Glimmer-1.5-30B-DERISKED-NVFP4`,
   `DRAFTER_DIR=/root/models/Muse-Glimmer-1.5-30B-NVFP4-assistant`,
   `NATIVE_BIN=/root/glimmer-build/TensorFold/zig-out/native/bin/tensorfold-native`.
3. Install zig 0.17.0 to `~/.local/bin` (sha256 `9e8d1166...34ff8`).
4. `bash scripts/prepare.sh --rebuild` → clones TF, applies patch, downloads
   checkpoints, `zig build` (~60 min on 16-core ARM64, single-binary link is
   the long pole).
5. Patch `config.sh` to inject `LD_LIBRARY_PATH=/usr/lib/wsl/lib` into
   `muse_engine_env` (WSL CUDA driver).
6. `bash start.sh` → systemd user unit `muse-glimmer-tensorfold` on :8007.

## Pitfalls hit

- **zig not on PATH** in native build path (Dockerfile downloads it, native
  path expects `~/.local/bin/zig`). Fixed by installing zig 0.17.0 manually.
- **CUDA_ERROR_NO_DEVICE** on first launch: WSL needs
  `LD_LIBRARY_PATH=/usr/lib/wsl/lib` to reach `libcuda.so.1`. Fixed by
  injecting `WSL_CUDA_LIB` into `muse_engine_env`.
- **Port 8007 conflict:** a previous session's vLLM Docker container
  (`vllm/vllm-openai:muse-glimmer-15`, official checkpoint) was still running
  on :8007. Stopped + removed it before launching the native TF engine.
- **llama-swap config edit:** `-watch-config` hot-reloads; no restart needed.

## Verification

- `/health` → `{"status":"ok","model":"Muse-Glimmer-1.5-DERISKED",...}`
- `/v1/models` → model listed with vision:true, tools:true, 262144 ctx.
- Chat completion via llama-swap alias `glimmer` → correct answer, DFlash-2
  active (accepted=52/360), 23-47 tok/s.

## Measured

See README.md. Single stream, DFlash-2, greedy, warm cache.