# RETIRED — 2026-12-30

Qwen3.8-27B TP=2 is **retired**. It is no longer a resident on c1/spark2.

This directory is kept for reference only:

- The `launch-tp2.sh` / `run_rank{0,1}.sh` / `tp2.env` scripts, patches, and
  bench harnesses are the historical `boot91` build.
- Do not launch from here without re-verifying the RoCE link (last measured
  109.16 Gb/s of 200G, lane-0 PHY errors) and the v6-stride→v11 draft-module
  regression (c1d 45.6 vs 85–89 tok/s).

The patch stack, kernel work, and measurement record remain valuable as a
reference for future TP=2 builds.
