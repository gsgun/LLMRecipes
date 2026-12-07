# Agent Build Notes — Cyber-Frost-35B-FP8 on RTX PRO 6000 (sm_120)

Written for an agent (or human) starting from zero. The README documents *what* this build is;
this file records the **machine contract, the launch gates, and the traps** that cost real time
to discover. Read this before running `start.sh`.

## 1. Machine contract

| Item | Value |
|---|---|
| Target GPU | NVIDIA RTX PRO 6000 Blackwell Workstation, 96 GB, compute capability **sm_120** |
| Host | Windows 11 + WSL2 (Ubuntu 24.04) + Docker Desktop; Docker daemon 29.10.1 |
| Engine | TensorFold (`flashnext`) built from source, native arch (not the shipped sm_121 binary) |
| Model snapshot | `Blackfrost-AI/Cyber-Frost-35B-FP8`, snapshot `dd99f578ab0e88d2e55eed13ee297dd5662b9953` |
| Drafter | DFlash2 snapshot `25e32e51fafed76458fcd12c9581183178f2f0f5` — **will not attach on this build; omit `--drafter`** |
| Loop adapter | `Looped-Qwen4-35B-A3B/mlx/default_t3` (opt-in; no-loop is the resident config) |
| Serving | `:8888` via `-p 8888:8888` bridge; context 262,144; `--parallel 7`; FP8 KV; built-in MTP |

### sm_120 vs sm_121
Upstream ships `sm_121` (DGX Spark GB10). The one-line fix is the arch guard in the TensorFold
Python tree (`torch/cuda/__init__.py` capability check) plus `-Dgpu=sm_120` at Zig build time.
`TensorFold/Dockerfile.sm120` is the overlay that installs the native-arch binary over the shipped
one. `TensorFold/Dockerfile.source` fetches the native-arch Zig toolchain (the bundled one is
cross-compiled for the Spark and will not run on x86-64).

## 2. Docker flags — exact forms that work here

These are not style choices; each one is a failure that was hit and fixed:

- **`--entrypoint` must come last** among `docker run` options. `-e` before it. Putting `-e`
  after `--entrypoint` yields `tensorfold serve: error: unrecognized arguments: -e`.
- **Use `-p 8888:8888`, not `--network host`.** Under WSL2 host networking, the published port is
  unreachable from inside the WSL distro — `health:000` forever. Bridge mode works.
- **Never use bind mounts.** Docker Desktop file sharing for a 58 GB model tree is unreliable on
  this host. Fill a named volume instead, streaming tar over stdin:
  ```
  sudo tar -C /srv/tfdata -cf - . | sudo docker run --rm -i -v tfdata:/data alpine tar -C /data -xf -
  ```
  Volume layout: `/data/snapshots/<hash>`, `/data/dflash/snapshots/<hash>`, `/data/loop_adapters/...`.
  The model files must be dereferenced (`cp -rL` from the HF cache) — HF blobs are symlinks and the
  engine reads real files.
- **`--gpus all --ipc host`** are both required (IPC for the multi-stream KV allocator).

## 3. Launch gates — what the engine will refuse, and the fix

| Gate | Engine message | Fix |
|---|---|---|
| Drafter path | `<path> is neither a directory nor a Hugging Face repo id` | Point at the snapshot dir inside the volume, not the HF cache root |
| Drafter attach | `drafter cannot attach (DecodeGraphWithDrafter)` | Drop `--drafter` entirely — MTP is built into the weights and is the measured resident config |
| Memory | `--parallel N needs X GiB ... budget leaves Y GiB: serve --parallel N-1` | Always take the engine's suggested value; par 8 does not fit at 262K on 96 GB |
| Restart loop | `RestartCount` climbing | This is a config error, not a crash — read the log, don't just restart |

A healthy resident prints `[tensorfold] serving Cyber-Frost-35B-FP8 at http://0.0.0.0:8888/v1` and
`drafts: MTP + copies`, then answers `/health` with 200 and `RestartCount=0` stable over an hour.

## 4. Bench protocol — how the published numbers were produced

- Warmups discarded; every cell is median of 3 runs.
- Decode cells are steady-state with warm prefix cache — best-case single-node numbers.
- Sampling materially changes throughput: the promotion-gate run at `temp=0.6` read 177.6 prose /
  280.3 code; the matrix at `temp=0` with thinking off reads 274.3 / 317.7. **Quote the sampler
  with the number.**
- Prefill above 16K is single-pass and varies widely with prefix-cache state — order-of-magnitude
  only. 4K and 16K are the gated, reproducible cells.
- ×16 oversubscribes the 7 stream slots; flat aggregate plus a TTFT step is expected, not a bug.

## 5. Verification & fallback

- Health: `curl -s http://127.0.0.1:8888/health` → 200; `/v1/models` lists `Cyber-Frost-35B-FP8`.
- GPU: ~41 GB resident for the no-loop config. Much less means the weights didn't load.
- The prior SGLang NVFP4 resident container is preserved as the fallback. To demote: stop the TF
  container, start SGLang, and record the window as open so the fleet router stops sending work to
  `:8888` until the swap is verified.

## 6. What this recipe deliberately does *not* claim

- Numbers are not comparable to upstream's DGX Spark tables (different GPU, precision path,
  drafter, context and sampler).
- DFlash2 is not used in the resident config; MTP at 59.7% acceptance is.
- Looped recurrent depth (`TF_FLASHNEXT_LOOP_PASSES`) is supported and benched (leg B: 111.3 prose /
  119.2 code) but **not** the resident — it costs ~40% of decode throughput for the loop passes.
