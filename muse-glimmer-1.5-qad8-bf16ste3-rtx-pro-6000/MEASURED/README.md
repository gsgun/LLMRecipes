# MEASURED — provenance

Raw capture from the orion bench sessions (engine logs under
`~/.cache/basalt/<engine-id>/engine.log`), uploaded verbatim. The harness
(`legbench.py`) lives on orion; arms differ only by engine commit / taper env.

| File | Arm |
|---|---|
| `qad8-8891-legA.json` | baseline `e3f5ce4`, :8891, 2026-12-29 17:19 |
| `qad8-8891-p0a.json` | `e8ad414` taper ON (default), 20:12 |
| `qad8-8891-p0b.json` | `e8ad414` taper OFF (`BASALT_QAD8_SPEC_TAPER=0`), 20:19 |
| `qad8-8891-p1a.json` | `ae680fc` P1 fused swiglu_quantize, leg 1, 22:50 |
| `qad8-8891-p1b.json` | `ae680fc` P1, leg 2 (repro), 22:55 |
| `qad8-rule1-ste3-v3.json` | quality gate: packed vs STE reference, n=4136 |
| `qad8-amax-profile.json` | per-layer MLP-down amax, 34-seq hook run (`qad8-venv` torch, CUDA) |

Field map: `c1_gen_tps` single-stream decode tok/s; `c12_*` the 12-slot
concurrent leg (`per_slot_med/min/max`, aggregate `agg_tok_s`);
`prefill4k_tps` server-reported prefill on the 3929-token prompt;
`dflash_acc_of_draft` accepted/drafted; `dflash_tau_per_gen` tau per gen.
