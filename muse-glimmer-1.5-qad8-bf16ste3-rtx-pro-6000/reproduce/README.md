# Reproduce — Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3 (Basalt pack)

This pack is a QAD8-BF16STE3 re-encode of
`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`. BF16 masters are retained
in the pack; FP4 caches are hot-grid-only with per-`Mat` MXFP8 dispatch.

## Provenance

| Field | Value |
|---|---|
| Source checkpoint | `Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED` (BF16 masters retained in pack) |
| Converter | Basalt fork `basalt-src-qad8` — `--qad8` dual-section converter (E4M3 master + FP4 decode cache, E2M1 + block scales). E2M1 rounding is bit-exact STE (strict-`>` ties, divide-by-2 exponent scaling); ties-even+reciprocal measured 6.5× the KLD. |
| Engine | Basalt fork — P0 spec-taper `e8ad414`, P1 fused SwiGLU+NVFP4 quantize `ae680fc` (bitwise-identical to two-step). Stock v0.11.0 release binary cannot load this pack. |
| Target | 1× NVIDIA RTX PRO 6000 Blackwell (`sm_120`), Windows 11 / WSL2 |
| Serve flags | `--spec 16`, `--vision dynamic`, `--kv int8` (FP8 KV), `--kv-pool 2621440` |
| Pack size | 48.0 GB |
| Pack SHA-256 | `e50566160e21750d6b7f906beba5a6fc6b03522e081a31ef4152f439eb24643e` — computed on orion after upload completion (HF upload log: DONE, 144.0 min). Verify with `sha256sum -c reproduce/SHA256SUMS`. |

## Rebuild outline

1. Obtain the source checkpoint above (BF16).
2. Build the `basalt-src-qad8` converter at the commits listed.
3. Run the `--qad8` converter against the source checkpoint; the dual-section
   pack is emitted as a single `.basalt` artifact.
4. Verify with `sha256sum -c reproduce/SHA256SUMS` (once populated) and serve
   per `start.sh` (`--spec 16 --vision dynamic --kv int8 --kv-pool 2621440`).

## Quality / performance (measured, see `../MEASURED/`)

- 4k prefill: 15,391 tok/s (P1, `ae680fc`) vs 14,468 tok/s baseline.
- P1 fused SwiGLU+NVFP4 quantize: bitwise-identical to the two-step reference
  (kernel parity gate, ≤1e-5).
- Full leg JSONs: `../MEASURED/qad8-8891-p0a/p0b/p1a/p1b.json`, amax profile:
  `../MEASURED/qad8-amax-profile.json`.
