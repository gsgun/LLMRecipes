# AGENT-BUILD-NOTES — MedGemma-2 26B A4B Ablit, Basalt, RTX PRO 6000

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

## Packs (on orion: `~/models/basalt/`)
| File | Bytes | SHA256 |
|---|---|---|
| `MedGemma-2-26B-A4B-it-abliterated.basalt` | 18,005,786,719 | `11de7e63088aaff872b9046277a55335251d15bd57a4fdd99fbf88615d209260` |
| `MedGemma-2-26B-A4B-it-abliterated-drafter.basalt` | 17.16 GiB on disk | `70d77e703a29d4e10d6abe76e5751682090704d6e9fca0b0ec04690cff97cf25` |

Both place only ~14.2–14.6 GiB on GPU; 1.4 GiB of experts stay in RAM
(`auto ram-experts=0.0GB pool=7`, `placed ram 1.4GiB`, `loaded … cuda0=14.2/14.6GiB ram=1.4GiB`).
This is the weight allocator's decision, not `--kv-pool` (tested: see below).

## Exact flags that work
Drafter (:8892, resident systemd `basalt-medgemma-drafter.service`):

```
basalt serve ~/models/basalt/MedGemma-2-26B-A4B-it-abliterated-drafter.basalt \
  --gpu 0 --kv fp8 --max-context 262144 --max-running 6 \
  --vision dynamic --host 0.0.0.0 --port 8892
```

No-drafter (:8893 test instance, tmux `nodraft`): same flags minus
`--vision dynamic`, plus `--kv-pool on`, pack
`MedGemma-2-26B-A4B-it-abliterated.basalt`. It loads `images=off` (vision
flag dropped). Starting it with `--vision dynamic` alongside :8892 raced on
first request in earlier probes; re-verify before trusting images.

## Gates
- **`--kv fp8` only.** `--kv` other than fp8 was not qualified; resident
  service uses fp8 and reports `kv=fp8 ctx=262144 max-running=6`.
- **`--host 0.0.0.0` for LAN.** `127.0.0.1` is localhost-only in WSL.
  Windows side still needs BOTH:
  `netsh interface portproxy add v4tov4 listenaddress=0.0.0.0 listenport=<PORT> connectaddress=172.20.168.77 connectport=<PORT>`
  AND a firewall rule (`netsh advfirewall firewall add rule name="WSL <PORT>" dir=in action=allow protocol=TCP localport=<PORT>`).
  Without the firewall rule, localhost answers but LAN requests hang
  indefinitely (observed on :8893, 30 s+ timeouts).
- **Load-time headroom warning.** Load is ~100–150 MB/s, ~135–183 s, and the
  RAM floor check needs ~4 GiB free RAM (`ram floor 4.0 GiB of <free> free`).
  With Glimmer (:8888) + ComfyUI (:8188) resident, GPU free before load was
  ~31.5 GiB and the third instance still loaded — but do not assume free
  headroom after two MedGemma instances are up (82.8 GiB used under 60 s load).
  Wait for `weights  loaded` in the log before probing; a first request
  fired early can hang.
- **`--kv-pool` does not move experts.** `--kv-pool full` on :8894: log line
  `kv-pool=full`, engine log `--kv-pool full: 9.36 GiB of KV held from start,
  never trimmed`, but placement identical: `placed cuda0 14.2GiB`,
  `loaded 15.6GiB cuda0=14.2GiB ram=1.4GiB`. `full` only pre-allocates the KV
  floor (`--max-running × --max-context`); it does not change expert tiers
  (`VRAM expert tier 11.97 GiB, 128 of 128 experts per layer`).
- **Do not restart :8892 casually** — it is the resident
  `basalt-medgemma-drafter.service`. Its first-request hang with a second
  `--vision dynamic` instance was a startup race; clean reload fixed it.

## systemd unit (verified, user service)
See the live unit at `~/.config/systemd/user/basalt-medgemma-drafter.service`
on orion:

```ini
[Unit]
Description=Basalt v0.11.0 MedGemma 2 26B A4B Ablit drafter (:8892)
After=network-online.target basalt-muse-glimmer.service

[Service]
Type=simple
WorkingDirectory=%h/basalt-v0.11.0/basalt-v0.11.0-linux-x64
Environment="PATH=%h/basalt-v0.11.0/basalt-v0.11.0-linux-x64/.venv/bin:/usr/local/cuda/bin:/usr/bin:/bin"
ExecStart=%h/basalt-v0.11.0/basalt-v0.11.0-linux-x64/bin/basalt serve %h/models/basalt/MedGemma-2-26B-A4B-it-abliterated-drafter.basalt --gpu 0 --kv fp8 --max-context 262144 --max-running 6 --vision dynamic --host 0.0.0.0 --port 8892
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
```

## Bench protocol (as run)
- cuda-xray v0.6.2 `llmprobe`: baseline :8893 vs candidate :8892, 3 clinical
  prompts (HCC, post-arthroplasty ambulation, acute dyspnea differential),
  max_tokens=200, temperature=0, warmup=1, blocks=3, ABBA. Result:
  `REJECTED_DRIFT` (telemetry on strix not orion; drift 13.8%/23.9% vs 5% gate).
  Slots: baseline median 251.6, candidate 303.2 tok/s, output parity 3/3.
- Fallback: urllib probe, 3 prompts × 2 reps per arm, ABBA interleaved,
  greedy temp=0, max_tokens=200. Server `timings.predicted_per_second`:
  no-drafter median 257.8 (n=6), drafter median 384.2 (n=6), draft
  acceptance 714/1243.
- :8893 images=off variant measured (no-drafter pack, `--kv-pool on`).

## Fallback / verification
- Health: `GET /v1/models` → 200 and model `loaded`; chat probe
  "What is the capital of France?" → `Paris`.
- If drafter pack fails to load, fall back to `PACK=plain PORT=8893 ./start.sh`.
- Prior serving: SGLang `medgemma2-26b-nvfp4` :8890, 131K context (replaced
  by this resident).
