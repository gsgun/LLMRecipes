# Reproducibility manifest

This model was produced with [Abliterix](https://github.com/wuwangzhang1216/abliterix)
`v1.12.2`. The files here let you verify and
reproduce it.

- `reproduce.json` — the full resolved configuration, environment, seed, dataset
  sources, winning-trial parameters, and per-shard weight SHA256.
- `SHA256SUMS` — checksums of the exported weight shards (verify with
  `sha256sum -c SHA256SUMS`).

## How to reproduce

```bash
pip install -U abliterix
abliterix --reproduce reproduce.json
```

Abliterix will verify the manifest integrity, diff your environment against the
one recorded below, apply the exact published winning trial without searching,
and independently re-measure KL divergence and refusal count. Metric drift is a
hard verification failure.

## Key facts

| Field | Value |
| :---- | :---- |
| Base model | `/home/gsgun/models/medgemma-2-26B-A4B-it` |
| Base revision | `None` |
| Independently reproducible | `False` |
| Seed | `565915002` |
| KL divergence | `0.039951108396053314` |
| Refusals | `26` / `100` |
| Python | `3.12.3` |
| Platform | `Linux-7.0.0-1025-nvidia-aarch64-with-glibc2.39` |
| CUDA (torch) | `13.2` |
| GPU driver | `580.178.04` |

## Package versions

| Package | Version |
| :------ | :------ |
| abliterix | 1.12.2 |
| torch | 2.15.0 |
| transformers | 5.23.0 |
| peft | 0.22.0 |
| optuna | 4.9.0 |
| accelerate | 1.16.0 |
| datasets | 4.8.5 |
| bitsandbytes | 0.50.2 |
| numpy | 2.5.5 |
| huggingface-hub | 1.33.0 |
