# Muse-Glimmer-1.5-30B-DERISKED-NVFP4 on RTX Spark (sm_121)

![Muse-Glimmer-1.5-30B-DERISKED-NVFP4 on RTX Spark](banner.webp)


**Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4** served on a single
**NVIDIA RTX Spark N1X (GB10, sm_121)** with **TensorFold** native CUDA,
**DFlash-2** speculative drafting, and **vision** — the Blackwell-native
NVFP4 mixed-precision path, on the ARM64 WSL2 host.

> **Port notice (gsgun/LLMRecipes):** this is MiaAI-Lab's DGX Spark recipe
> (`Muse-Glimmer-1.5-DGX-Spark`, Apache-2.0) built for the **RTX Spark N1X
> (sm_121)** on a Windows 11 / WSL2 ARM64 host. The engine is the same patched
> TensorFold (`7436b454` + `0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch`,
> which adds the `muse_glimmer_nvfp4` CUDA family + DFlash-2). The only
> rtx-specific change is the **native (non-Docker) build** and the
> **`LD_LIBRARY_PATH=/usr/lib/wsl/lib`** injection so the binary reaches the
> WSL CUDA driver. Everything below is upstream's documentation for the
> original DGX Spark target, plus the rtx deltas.

---

## Highlights

- **NVFP4 mixed precision (ModelOpt 0.48.0):** FP8 attention + NVFP4 MLP, the
  Blackwell-native `mm_fp4` tensor-core path. `muse_glimmer_nvfp4` family:
  `mlp=fp4, attn=fp8, fp8-e4m3 paged KV (272 B/plane, per-32)`.
- **DFlash-2 speculative drafting:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`
  drafter, lossless 63-node coupled Gumbel-max tree speculation.
- **Vision:** 50-layer ViT-G/14 perception encoder, up to 8 images, 65536 image tokens.
- **262,144-token context**, FP8 KV cache, 4 concurrent streams.
- **Native aarch64 build:** zig 0.17.0 + nvcc (CUDA 13.x) → `tensorfold-native`
  (272 MB ARM64 ELF), no Docker required.

## Measured on this build (RTX Spark N1X, sm_121)

Single stream, DFlash-2 on, greedy (`temperature=0`), thinking off, warm prefix cache:

| Metric | Value |
|---|---|
| Decode throughput | 23–47 tok/s (single stream) |
| TTFT | 0.21–0.35 s |
| DFlash-2 acceptance | 8.8–31% (prompt-dependent) |
| VRAM active | 37.57 GB |
| KV pool | 2052 free (of 2052) |
| Max batch | 4 |

## Build

```bash
# On rtx WSL (Ubuntu 24.04, ARM64):
cd /root/glimmer-build
# config.sh: DERISKED=1, RUNTIME=native, SM=121, MODEL_DIR=/root/models/Muse-Glimmer-1.5-30B-DERISKED-NVFP4
bash scripts/prepare.sh --rebuild   # clones TF @ 7436b45, applies patch, downloads zig 0.17.0, zig build
bash start.sh                        # serves on :8007 (systemd user unit muse-glimmer-tensorfold)
```

**rtx delta:** the native build needs `zig` on PATH (`~/.local/bin/zig`) and
the serve needs `LD_LIBRARY_PATH=/usr/lib/wsl/lib` (WSL CUDA driver). The
recipe's `config.sh` injects `WSL_CUDA_LIB=/usr/lib/wsl/lib` into the engine
env automatically.

## Serve command (what start.sh runs)

```bash
tensorfold-native serve \
  /root/models/Muse-Glimmer-1.5-30B-DERISKED-NVFP4 \
  --name Muse-Glimmer-1.5-DERISKED \
  --port 8007 --host 0.0.0.0 \
  --context 262144 --parallel 4 \
  --backend cuda \
  --drafter /root/models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --vision --vision-max-images 8 \
  --metrics-open
```

## llama-swap wiring

Added to rtx's `C:\Users\orion\Projects\local-llm\llama-swap\config.yaml` as
`muse-glimmer-derisked` (aliases `glimmer`, `local-glimmer`), proxying
`http://127.0.0.1:8007`, in the `local` swap group.

## License

Apache-2.0 (upstream MiaAI-Lab recipe + TensorFold). Checkpoint: Blackfrost-Research
DERISKED-NVFP4 (Apache-2.0). Drafter: meta-models NVFP4-assistant.
