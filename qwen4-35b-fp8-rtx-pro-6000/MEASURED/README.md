# Measured on RTX PRO 6000 Blackwell (sm_120), orion, 2026-12-07

Same harness (`scripts/bench.py`), 2 warmups discarded per run, 262144 ctx / FP8 KV / 7 streams.
Leg A baseline = SGLang NVFP4 abliterated resident on the same GPU.

| Metric | SGLang NVFP4 (baseline) | TF no-loop | TF loop t2 | TF loop t3 |
|---|---|---|---|---|
| Prose decode | 42.2 tok/s | **177.6** | 170.4 | 111.3 |
| Code decode | 152.1 tok/s | **280.3** | 243.4 | 119.2 |
| Prefill 4K | 18,886 tok/s | 13,041 | 9,421 | 7,292 |
| Prefill 16K | 20,336 tok/s | **20,960** | 13,898 | 10,400 |
| Conc x4 agg | 344.4 | **414.7** | 348.3 | 217.0 |
| Conc x8 agg | 411.7 | **576.1** | 425.7 | 324.3 |
| TTFT prose | 0.197 s | **0.030** | 0.041 | 0.057 |

Drafter: built-in MTP (accept ~59.7%, 2.36 tok/round). The DFlash2 drafter snapshot fails
`cannot attach (DecodeGraphWithDrafter)` against this checkpoint — MTP-only is the working leg.

## Porting notes (sm_121 -> sm_120)
1. `TensorFold/Dockerfile.source`: hardcoded `zig-aarch64-linux` URL -> `zig-$(uname -m)-linux`.
   Without it an x86_64 host runs Zig under qemu and dies at link with
   `ld.lld: ... is incompatible with elf64-x86-64` after ~80 min.
2. `TensorFold/Dockerfile.sm120`: installs the `-Dgpu=sm_120` product binary over BOTH
   `/opt/tensorfold/native/bin/` (what the entrypoint resolves) and `/opt/tensorfold/bin/`
   (the shipped DGX Spark sm_121 binary).
3. Cyber-Frost ships tiktoken-only (no `tokenizer.json`); the engine loads all layers, then
   fails the tokenizer read and restart-loops. Fix: copy a sibling Qwen4 `tokenizer-compat/`
   set into the snapshot.
4. Docker Desktop on WSL2: bind mounts render empty (the file-share bridge dies while the
   daemon keeps working). Workaround used here: named docker volume filled by tar-over-stdin.
5. `--network host` is unreachable from WSL/Windows/LAN on Docker Desktop; publish with
   `-p 8888:8888` on the bridge network instead.
6. Recipe defaults (`PARALLEL=16`, `CONTEXT=524288`) do not fit 96 GB with loop passes; the
   engine's own sizing error is authoritative — `--parallel 7` at 262144 ctx.


## Full decode matrix (2026-12-07, follow-up session)

`temp=0`, thinking off, median of 3 runs/cell, warmup discarded, 262K ctx / par 7 / FP8 KV / MTP.
Decode cells steady-state (warm prefix cache).

| Concurrency | Prose agg (/str, TTFT) | Code agg (/str, TTFT) |
|---|---|---|
| x1 | 274.3 (282.2, 29 ms) | 317.7 (324.4, 19 ms) |
| x2 | 266.8 (135.8, 41 ms) | 320.9 (163.8, 38 ms) |
| x4 | 517.6 (132.5, 59 ms) | 577.7 (149.7, 60 ms) |
| x8 | 656.3 (123.8, 109 ms) | 753.6 (144.5, 134 ms) |
| x16 | 655.7 (122.4, 2187 ms) | 738.6 (144.5, 1819 ms) |

x16 oversubscribes the 7 stream slots (par 7 is the engine's memory-sizing verdict at 262K on 96 GB), hence flat aggregate + TTFT step.

Prefill (single-pass estimates, 32K+; 4K/16K from the gated bench above):
32K ~42.3K tok/s (774 ms) - 64K ~41.9K (1564 ms) - 128K ~56.2K (2331 ms). High variance from prefix-cache state; order-of-magnitude only.

Sampler sensitivity: promotion-gate run (temp 0.6, bench defaults) read 177.6 prose / 280.3 code / 576.1 agg@8 on the same build - the delta vs this matrix is the sampler, not the engine.
