# Licenses and attributions for this recipe directory.

## Base model weights
Muse-Glimmer-1.5-30B-DERISKED (Blackfrost-Research) is distributed under the
Apache-2.0 license. This pack is a derivative: the derisked checkpoint
re-encoded into the Basalt QAD8-BF16STE3 layout (see `AGENT-BUILD-NOTES.md`).
Blackfrost-Research has not endorsed this build. The upstream
MiaAI-Lab `Muse-Glimmer-1.5-DGX-Spark` recipe documentation informed the
deployment shape; no upstream recipe code is redistributed here.

## Serving stack
Basalt engine — this build is a fork (`basalt-src-qad8-v012`) of the Basalt
v0.12.0 tree carrying the QAD8 pack path, the batch-aware spec taper (P0) and
the fused SwiGLU+NVFP4 quantize epilogue (P1). See the Basalt repository's
license/attributions in the upstream release; fork deltas are Apache-2.0.

## Tokenizer / config
Shipped inside the `.basalt` pack, carried over from the base checkpoint.

## This recipe (documentation, scripts, notes, benchmarks)
Apache-2.0 — Copyright (c) 2026 GSGun.
