# AGENT-BUILD-NOTES — Muse-Glimmer QAD8-BF16STE3, Basalt fork, RTX PRO 6000

Zero-to-running doc for an agent. The README is the human doc; this is the
machine contract and every gate hit on the way.

## Machine contract

- Host: orion (DESKTOP-OIHC890), Windows 11 / WSL2 Ubuntu. LAN IP
  192.168.8.136; the GPU + servers live in WSL (172.20.x.x) — reach them via
  the Windows portproxy, and from the fleet via `ssh orion 'wsl bash -c ...'`.
- GPU: NVIDIA RTX PRO 6000 Blackwell Workstation 96 GiB, `sm_120`, 188 SM,
  driver 621.14. Compile `-DBASALT_CUDA_CC=120`.
- Engine: **fork** `~/basalt-src-qad8-v012` (Basalt **v0.12.0** tree + qad8
  deltas), resident unit runs directly from `~/basalt-src-qad8-v012` so
  binary and `serve/` Python match (`ec4de553`, md5
  `0131d032c80bbccfd317138518993418`). Fork line: `09a63c28` (v0.12.0) ->
  `0144f2a0` (converter) -> `bc240435` (load path) -> `bda8084e` (kernels) ->
  `03fb4703` (`load_vocab` qad8-hot) -> `5ee3c834` (`w_tiles`/`mx8`/profile/taper)
  -> `ec4de553` (prompt `add_norm` fix). Rollbacks kept: `~/basalt-src-qad8/bin/basalt-p1`
  (v0.11 P1 `ae680fc`, md5 `0d1aeb19…`), `basalt-p0` (`e8ad414`, md5 `c65b0bfa…`).
- Runtime venv: `~/basalt-v0.11.0/basalt-v0.11.0-linux-x64/.venv` — passed as
  `--python .../bin/python3` and it MUST be the last argument.
- Pack: `~/models/basalt/Muse-Glimmer-1.5-30D-DERISKED-QAD8-BF16STE3.basalt`
  48,032,423,764 bytes (HF mirror:
  `gsgun/Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3-Basalt`).

## Build the fork (orion WSL)

```bash
cd ~/basalt-src-qad8-v012
export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH
ninja -C build basalt          # full binary; sub-targets: prefill_fp4 kernels model_museglimmer window_gemm
cp build/basalt bin/basalt
```

Kernel parity gate (every kernel change, before it ships):

- `tests/kernels/fp4_dense_tma_test.cpp` has no ninja target unless
  `BASALT_MODEL_QWEN4EXP=ON`; hand-build instead — compile the test with
  `-DBASALT_CUDA_CC=120 -DBASALT_NVTX=1 -Iinclude -isystem
  /usr/local/cuda/targets/x86_64-linux/include{,/cccl} -O3 -DNDEBUG
  -std=c++20`, link `build/lib{prefill_fp4,window_gemm,kernels,kernels_tile,core,model_file,platform}.a`
  + `libcudart_static.a` (add `-L/usr/local/cuda/lib64`). P1 gate output:
  `fp4 dense swiglu_quantize: bitwise swiglu_scaled+quantize's`.
- Decode-side: `ninja -C build window_gemm_parity` then
  `./window_gemm_parity` (parity+hashes) and `--bench-glimmer {1|3}` (perf).

## Production unit (verbatim)

`~/.config/systemd/user/basalt-muse-glimmer.service`:

```ini
[Unit]
Description=Basalt qad8 Muse-Glimmer-1.5-30B DERISKED QAD8 BF16-STE3 (:8888)
After=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/basalt-src-qad8
Environment="PATH=/usr/local/cuda/bin:/usr/bin:/bin:/home/gsgun/basalt-v0.11.0/basalt-v0.11.0-linux-x64/.venv/bin"
ExecStart=%h/basalt-src-qad8/bin/basalt serve %h/models/basalt/Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3.basalt --gpu 0 --kv int8 --max-context 393216 --max-running 12 --kv-pool 2621440 --vram-reserve-mib 1536 --spec 16 --vision dynamic --host 0.0.0.0 --port 8888 --python %h/basalt-v0.11.0/basalt-v0.11.0-linux-x64/.venv/bin/python3
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
```

Flags contract: `--kv int8` (FP8 KV), `--kv-pool 2621440`,
`--vram-reserve-mib 1536`, `--spec 16`, `--vision dynamic`. No MX8 env
(`BASALT_QAD8_MX8_TENSORS` unset = hot-grid-only FP4). Spec taper env
`BASALT_QAD8_SPEC_TAPER` defaults ON; `=0` disables.

## Gates hit (do not rediscover)

- **Stock release binaries cannot serve this pack** (v0.11.0 *and* v0.12.0:
  neither supports the `fp4` section / `.fp4.scale` tensors); use the qad8 fork build.
- `--python` not-last => engine misparses args. Always last.
- A `systemd-run --user --unit=...` transient does NOT survive the WSL VM
  power-cycling; the keepalive (`schtasks WSLKeepAlive` on the Windows host)
  and enabled user units are what hold the resident.
- Cold load ~3 min; poll `GET /v1/models` until `data[0].status.value ==
  "loaded"`. Reasoning model: tiny `max_tokens` ends `finish_reason: length`
  with `content: null` plus reasoning — healthy, not an error.
- For solo-GPU bench legs: stop `basalt-muse-glimmer`,
  `basalt-medgemma-derisked`, `derisk-keepalive.timer`, pause the Strix
  hermes-sentinel cron (`hermes cron pause 5540376df113`), bench, then
  restore all four and re-check both ports `loaded`.
- Bench port discipline: candidate engines bench on :8891
  (`run8891-p0.sh` pattern = prod flags, port swapped); `:8888` only changes
  on explicit promotion.

## Bench protocol (reproduce the README table)

`legbench.py <tag>` on orion writes `qad8-8891-<tag>.json`: C1 single-stream
gen tok/s, C12 = 12 slots concurrently, 4k prefill (3929-tok prompt),
dflash acceptance. Warm engine, no warmup discard beyond the first request,
greedy. Arms in the README differ ONLY by engine commit / taper env — same
harness, same prompts, solo GPU. C12 per-slot deltas under ~15% are noise
(wide bimodal distribution); prefill and C1 are stable repeatable.

Quality gate: `qad8-rule1-ste3` harness (KLD + top-1 vs fp16 STE reference,
n=4136) — `MEASURED/qad8-rule1-ste3-v3.json`.

## Verification

- `curl :8888/v1/models` -> `loaded`; chat completion answers.
- Cross-node: LiteLLM (:4000 on strix) route `orion` -> 192.168.8.136:8888
  completes E2E.
- VRAM co-residency: `nvidia-smi` ~40/97 GiB with MedGemma :8894 up; >=15 GiB
  free maintained through all legs.
