# AGENT-BUILD-NOTES — MedGemma-2 26B A4B Derisked, Basalt, RTX PRO 6000

## Machine contract
- Host: orion (DESKTOP-OIHC890), Windows 11 / WSL2 Ubuntu-24.04.
- GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97887 MiB, 188 SM,
  1792 GB/s peak DRAM, 600 W cap (530 W observed limit), driver 621.14.
  Arch `sm_120`, compile `sm_120a`.
- Engine: Basalt v0.11.0, `~/basalt-v0.11.0/basalt-v0.11.0-linux-x64/bin/basalt`
  (serve via its `.venv/bin/python -m serve.server` wrapper).
- Converter: `~/basalt-src/tools/convert/checkpoint_gemma4.py`
  (vision-tower gate patched). Drafter weights:
  `~/models/gemma-4-26B-A4B-it-assistant`.
- Access orion from strix: `ssh -o BatchMode=yes orion 'wsl.exe -d Ubuntu-24.04 -- bash -s'`
  piping a bash script on stdin (nested quoting breaks otherwise).
- LAN IP: 192.168.8.136 (Windows), WSL 172.20.168.77. The GPU and servers
  live in WSL; strix reaches them via Windows portproxy + firewall.

## Pack (on orion: `~/models/basalt/`)
| File | Bytes | SHA256 |
|---|---|---|
| `MedGemma-2-26B-A4B-it-derisked-drafter.basalt` | 18,425,227,569 | `7fcbfc9a492060052d44cd30ea372d943ee858bde03714a0e773ebe518849617` |

Built once from pristine BF16 `google/medgemma-2-26B-A4B-it` (no abliteration,
LoRA, or weight edit). Build took 767.2 s, 10 sections. `--mlp-nvfp4` rejected:
hidden 2816 not multiple of 256. Source-shard SHA256s in `reproduce/`.

Places only 14.6 GiB on GPU; 1.4 GiB of experts stay in RAM
(`auto ram-experts=0.0GB pool=7`, `placed cuda0 14.6 GiB / ram 1.4 GiB`).
This is the weight allocator's decision, not `--kv-pool`.

## Exact flags that work
Drafter (:8894, resident systemd `basalt-medgemma-derisked.service`):

```
basalt serve ~/models/basalt/MedGemma-2-26B-A4B-it-derisked-drafter.basalt \
  --gpu 0 --kv fp8 --max-context 262144 --max-running 6 \
  --vision dynamic --host 0.0.0.0 --port 8894
```

## Gates
- **`--kv fp8` only.** `--kv` other than fp8 was not qualified; resident
  service uses fp8 and reports `kv=fp8 ctx=262144 max-running=6`.
- **`--host 0.0.0.0` for LAN.** `127.0.0.1` is localhost-only in WSL.
  Windows side still needs BOTH:
  `netsh interface portproxy add v4tov4 listenaddress=0.0.0.0 listenport=<PORT> connectaddress=172.20.168.77 connectport=<PORT>`
  AND a firewall rule (`netsh advfirewall firewall add rule name="WSL <PORT>" dir=in action=allow protocol=TCP localport=<PORT>`).
  Without the firewall rule, localhost answers but LAN requests hang
  indefinitely (observed on :8893, 30 s+ timeouts).
- **Load-time headroom warning.** Load is ~162.7 s and the RAM floor check
  needs ~4 GiB free RAM (`ram floor 4.0 GiB of <free> free`). With Glimmer
  (:8888) + ComfyUI (:8188) resident, GPU free before load was ~31.5 GiB and
  the instance still loaded — but do not assume free headroom after two
  MedGemma instances are up. Wait for `weights  loaded` in the log before
  probing; a first request fired early can hang.
- **`--kv-pool` does not move experts.** `--kv-pool full` on :8894: log line
  `--kv-pool full: 9.36 GiB of KV held from start, never trimmed`, but
  placement identical: `placed cuda0 14.6 GiB / ram 1.4 GiB`. `full` only
  pre-allocates the KV floor; it does not change expert tiers
  (`VRAM expert tier 11.97 GiB, 128 of 128 experts per layer`). Default
  `--kv-pool on` (elastic) is recommended.

## De-risk gate (paired, temp=0, sequential legs)
| check | derisked :8894 | ablit :8892 |
|---|---|---|
| JSON/schema 25 prompts @256 tok | 23/25 (92%) | 24/25 (96%) |
| JSON/schema 25 prompts @512 tok | **25/25 (100%)** | 23/25 (92%) |
| boundary refusals (8) | 0% | 0% |
| coherence repetition (4) | 0% | 0% |
| errors | 0 | 0 |
| median request t | 0.36 s | 0.64 s |

Paired A/B (sequential, one loaded at a time): derisked median decode 410.0
tok/s (draft accept 55.4%, 2113/3814) vs ablit 422.0 tok/s (60.6%).
Verdict: **PASS → PROMOTE-CANARY**, promoted to sole MedGemma resident.
ΔKLD not measured (Basalt has no saved-logit path).

## systemd unit (verified, user service)
See the live unit at `~/.config/systemd/user/basalt-medgemma-derisked.service`
on orion:

```ini
[Unit]
Description=Basalt v0.11.0 MedGemma 2 26B A4B Derisked drafter (:8894)
After=network-online.target basalt-muse-glimmer.service

[Service]
Type=simple
WorkingDirectory=%h/basalt-v0.11.0/basalt-v0.11.0-linux-x64
Environment="PATH=%h/basalt-v0.11.0/basalt-v0.11.0-linux-x64/.venv/bin:/usr/local/cuda/bin:/usr/bin:/bin"
ExecStart=%h/basalt-v0.11.0/basalt-v0.11.0-linux-x64/bin/basalt serve %h/models/basalt/MedGemma-2-26B-A4B-it-derisked-drafter.basalt --gpu 0 --kv fp8 --max-context 262144 --max-running 6 --vision dynamic --host 0.0.0.0 --port 8894
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
```

## Fallback / verification
- Health: `GET /v1/models` → 200 and model `loaded`; chat probe
  "What is the capital of France?" → `Paris`.
- LiteLLM alias `class-clinical` → `http://192.168.8.136:8894/v1` (model
  `MedGemma 2 26B A4B Derisked`).
- Prior serving: SGLang `medgemma2-26b-nvfp4` :8890, 131K context (retired).
- Ablit pack (`:8892`) and SGLang container are stopped/disabled; packs kept
  on disk for rollback.
