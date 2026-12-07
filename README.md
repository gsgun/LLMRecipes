# LLMRecipes

Working recipes for serving large models on hardware that wasn't the vendor's target. Every entry here has been **built and benchmarked on real hardware**, with the measured numbers and the porting patches recorded alongside it.

## Recipes

| Recipe | Target hardware | Ported from | Status |
|---|---|---|---|
| [`qwen4-35b-fp8-rtx-pro-6000/`](qwen4-35b-fp8-rtx-pro-6000/) | 1× NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`), Windows 11 / WSL2 | [MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark) (`sm_121`) | deployed as resident, benchmarked |

## How these are produced

Each recipe is a fork of the upstream vendor recipe with the minimum set of patches needed to build and serve on the target GPU, plus a measurement record:

- **Port patches** are kept as real commits with the failure each one fixes in the message (the error text, not a summary).
- **Benchmarks** are measured on the target box with the recipe's own harness, warmups discarded, and recorded as raw JSON so numbers are auditable.
- **Reachability and promotion** are proven with a real chat completion from a second machine, not a health endpoint alone.

## Notes on measurement

Numbers in these repos are single-node, single-GPU, same-harness A/B runs. They are useful for choosing a resident engine for a given workload shape; they are not comparable across recipes unless the harness and prompt set match.

## License

Recipe content retains its upstream license (Apache-2.0 for the TensorFold recipes). Each recipe directory carries its own `LICENSE` and `NOTICE`.
