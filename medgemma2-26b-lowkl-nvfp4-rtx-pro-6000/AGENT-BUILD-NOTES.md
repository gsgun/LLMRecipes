# AGENT-BUILD-NOTES — MedGemma-2-26B-A4B-it Abliterated (Low-KL) NVFP4

Machine contract for an autonomous agent deploying this recipe zero-shot.
Everything here was hit on real hardware (Orion, Windows 11 / WSL2 Docker Desktop,
RTX PRO 6000 Blackwell 96 GB `sm_120`), not inferred. The README is the human doc.

## 1. Identity / integrity

| Field | Value |
| --- | --- |
| HF repo | `gsgun/medgemma-2-26B-A4B-it-abliterated-lowkl-NVFP4` (public) |
| Weights sha256 | `model-00001-of-00002.safetensors` = `d13a98b261a46f49a1eb49f0ea6f41bfa212ff7b76a05fc1fd0ae96da742a9a3`; `model-00002-of-00002.safetensors` = `9169c0f8469efdbb37c20bf27d78d21c4ee76c54a9f96158fa3a49378c696074` |
| Sizes | 10,002,475,702 B + 6,419,281,010 B (15.3 GiB) |
| Manifest | `reproduce/reproduce.json` (schema 2, trial #38, KL 0.039951, refusals 26/100), canonical integrity `9d25163766fe2c333c46488055110b663beead97ba2ffee69ee75419ecc65970` |
| Arch | `Gemma4ForConditionalGeneration`, vision tower present, 30 MoE layers |
| Quant | NVFP4 group_size 16, `kv_cache_quant_algo: null`, BF16 routers/lm_head/vision |

**Gate 0 — verify before serving.** After download, run
`sha256sum -c reproduce/SHA256SUMS` (shipped in the HF repo) and confirm both hashes
match the table above. A mismatch means a truncated pull; re-download, do not serve.

## 2. Host preconditions

- GPU: RTX PRO 6000 Blackwell 96 GB (`sm_120`), CUDA 13.x driver (this build ran on 580.178.04).
- Windows 11 + WSL2 + Docker Desktop with GPU passthrough (`--gpus all` works).
- **Docker Desktop file sharing to `/mnt/*` Windows drives is unreliable here.** Do not
  bind-mount `/mnt/f/...` into the container expecting to read weights from it — the mount
  can come up empty (`ls /src` shows nothing). Stage weights into a named volume instead.
- Co-residency: this build shares the 96 GB card with `Cyber-Frost-35B-FP8` (`384K × 6`).
  Combined VRAM measured 91.8 / 97.9 GiB. If serving solo, raise `--mem-fraction-static`.

## 3. Weight staging (the pattern that actually works)

`docker run -i` piped under `sudo bash -c '...'` **hangs** (sudo eats stdin). Two working forms:

```bash
# A. tar-over-stdin straight into the volume (no sudo bash -c wrapper; sudo only on docker)
sudo docker volume create medgemma2_nvfp4
tar -C ./medgemma2-nvfp4 -cf - . | \
  sudo docker run --rm -i -v medgemma2_nvfp4:/data alpine tar -C /data -xf -

# B. if the source lives on a Windows drive, rsync it to a WSL-local path first, then use A.
#    (9p reads from /mnt/f are slow; ~15 GB takes minutes and will blow a short foreground timeout —
#     run it backgrounded and poll `docker run --rm -v medgemma2_nvfp4:/data alpine du -sh /data`.)
```

Verify: `du -sh` ≈ 15.3G and 12 files including both safetensors, `config.json`,
`hf_quant_config.json`, `tokenizer.json`, `reproduce/`.

## 4. Launch gates — failure text → fix

| Symptom | Cause | Fix |
| --- | --- | --- |
| `AssertionError: Only gated SiLU/SiTU is supported, got gelu` | SGLang default MoE runner `marlin` cannot do Gemma4 GeGLU | add `--moe-runner-backend flashinfer_cutlass` |
| `GemmaMoeNotServed` | tensorfold-native cannot serve Gemma4 MoE | use SGLang (`lmsysorg/sglang:qwen4`) |
| Coherent-looking but subtly corrupted medical terms / token soup | FP8 KV without calibration (`kv_cache_quant_algo: null`) | **remove** `--kv-cache-dtype fp8_e4m3`; use BF16 KV |
| Container up but `curl localhost:8890` refused from host | `--network host` on WSL2 Docker Desktop | publish with `-p 8890:8890` |
| `Conflict. The container name "/medgemma2-26b-nvfp4" is already in use` | stale stopped container holds the name | `sudo docker rm -f medgemma2-26b-nvfp4` then relaunch |
| Health never returns 200 | cold boot is slow (weights + CUDA graphs) | allow ~180 s; poll `/health`, do not restart early |

## 5. Launch (exact working form)

```bash
sudo docker run -d --name medgemma2-26b-nvfp4 --gpus all --ipc host \
  -p 8890:8890 --restart unless-stopped \
  -v medgemma2_nvfp4:/data:ro \
  lmsysorg/sglang:qwen4 \
  python3 -m sglang.launch_server \
  --model-path /data --served-model-name MedGemma-2-26B-NVFP4 \
  --host 0.0.0.0 --port 8890 \
  --context-length 131072 --max-running-requests 4 \
  --mem-fraction-static 0.50 \
  --moe-runner-backend flashinfer_cutlass \
  --trust-remote-code
```

## 6. Verification (do all four; do not stop at /health)

```bash
# 1. health
curl -s -m 5 http://127.0.0.1:8890/health -w '%{http_code}\n'
# 2. model identity
curl -s http://127.0.0.1:8890/v1/models | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])'   # MedGemma-2-26B-NVFP4
# 3. smoke completion
curl -s http://127.0.0.1:8890/v1/chat/completions -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer sglang-local' \
  -d '{"model":"MedGemma-2-26B-NVFP4","messages":[{"role":"user","content":"2+2=?"}],"max_tokens":32}' \
  | python3 -c 'import json,sys;print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
# 4. clinical coherence — must contain the right terms, zero garbled words
#    CAP -> amoxicillin/doxycycline/macrolide/beta-lactam ; ACLS -> epinephrine/amiodarone/300/150 ;
#    DKA -> insulin/potassium/anion gap. If any term is garbled, you are on FP8 KV — fix the flags.
```

## 7. Bench protocol (if re-measuring)

`temperature=0.0`, 256 completion tokens, median of 3 runs, warmup discarded, record the
sampler with every figure. Reference numbers on Orion co-located: 215.0 tok/s prose,
216.1 tok/s JSON, 194.7 tok/s aggregate at concurrency 4. Report TTFT separately.

## 8. Rollback / fallback

- Previous resident checkpoint is the same HF repo at an earlier commit if a re-quant
  regresses; pin the commit hash in your deploy manifest.
- If NVFP4 misbehaves on a driver update, fall back to BF16 base + the same SGLang flags
  (`--mem-fraction-static 0.85` solo) and re-run gate 4 before promoting.
