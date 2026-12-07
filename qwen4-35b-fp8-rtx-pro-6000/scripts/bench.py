#!/usr/bin/env python3
import sys, time, json, urllib.request, concurrent.futures

URL = "http://127.0.0.1:8888/v1/chat/completions"
METRICS_URL = "http://127.0.0.1:8888/metrics"
MODEL = "Qwen4-35B-FP8"

def get_metrics():
    try:
        with urllib.request.urlopen(METRICS_URL, timeout=5) as r:
            txt = r.read().decode()
        out = {}
        for line in txt.splitlines():
            if line.startswith("tensorfold:mtp_drafted_total ") or line.startswith("tensorfold:mtp_accepted_total ") or line.startswith("tensorfold:generation_tokens_total "):
                k, v = line.split()[:2]
                out[k.split(":")[1]] = float(v)
        return out
    except Exception:
        return {}

def req(messages, max_tokens=256, temp=0.0, thinking=False):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    data = json.dumps(body).encode()
    r = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    text = []
    usage = None
    with urllib.request.urlopen(r, timeout=300) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or delta.get("reasoning_content") or ""
                if c:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    text.append(c)
    t_end = time.perf_counter()
    pt = (usage or {}).get("prompt_tokens", 0)
    ct = (usage or {}).get("completion_tokens", chunks)
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_t = (t_end - t_first) if t_first and t_end > t_first else 1e-9
    dec_tps = (ct - 1) / gen_t if ct > 1 else ct / (t_end - t0)
    pref_tps = pt / ttft if ttft > 0 else 0
    full_text = "".join(text)
    return {
        "pt": pt, "ct": ct, "ttft": round(ttft, 4), "total": round(t_end - t0, 4),
        "pref_tps": round(pref_tps, 1), "dec_tps": round(dec_tps, 2),
        "text": full_text,
        "preview": full_text[:80].replace("\n", " "),
    }

m0 = get_metrics()
# Warmup
_ = req([{"role": "user", "content": "Say hi"}], max_tokens=16)

r_prose = req([{"role": "user", "content": "Write a clear, detailed technical explanation of how B-trees work in modern relational databases, including page splits and concurrency control."}], max_tokens=256)
print("PROSE_SHORT:", json.dumps({k: v for k, v in r_prose.items() if k != "text"}))

r_code = req([{"role": "user", "content": "Write a complete, well-structured Python implementation of an LRU cache with TTL expiration and thread safety, plus unit tests."}], max_tokens=256)
print("CODE_SHORT:", json.dumps({k: v for k, v in r_code.items() if k != "text"}))

filler = ("The quick brown fox jumps over the lazy dog while distributed consensus protocols coordinate state transitions across replicated shards. " * 200)
r_4k = req([{"role": "user", "content": filler + "\nRemember the secret code 948271.\n" + filler[:2000] + "\nWhat is the secret code and summarize the text in 4 sentences?"}], max_tokens=128)
ok4 = "948271" in r_4k["text"]
print("PREFILL_4K:", json.dumps({k: v for k, v in r_4k.items() if k != "text"}), f"RECALL_OK={ok4}")

filler16 = ("In systems engineering, memory bandwidth, cache locality, and warp occupancy determine effective throughput on modern accelerators. " * 850)
r_16k = req([{"role": "user", "content": filler16 + "\nThe target identifier is ZQ-7741.\n" + filler16[:4000] + "\nState the target identifier and explain memory bandwidth bottlenecks."}], max_tokens=128)
ok16 = "ZQ-7741" in r_16k["text"]
print("PREFILL_16K:", json.dumps({k: v for k, v in r_16k.items() if k != "text"}), f"RECALL_OK={ok16}")

for n in (4, 8):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(req, [{"role": "user", "content": f"Request {i}: Explain quicksort vs mergesort in detail with Python code."}], 128) for i in range(n)]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_ct = sum(x["ct"] for x in res)
    print(f"CONC_{n}: wall={wall:.3f}s tot_ct={tot_ct} agg_tps={tot_ct/wall:.1f} mean_dec_tps={sum(x['dec_tps'] for x in res)/n:.1f}")

m1 = get_metrics()
if m0 and m1:
    d_dr = m1.get("mtp_drafted_total", 0) - m0.get("mtp_drafted_total", 0)
    d_ac = m1.get("mtp_accepted_total", 0) - m0.get("mtp_accepted_total", 0)
    d_gt = m1.get("generation_tokens_total", 0) - m0.get("generation_tokens_total", 0)
    acc = (100.0 * d_ac / d_dr) if d_dr > 0 else 0.0
    rounds = max(1.0, d_gt - d_ac)
    print(f"MTP: drafted={int(d_dr)} accepted={int(d_ac)} ({acc:.1f}%) gen={int(d_gt)} tok_per_round={d_gt/rounds:.2f}")

if not (ok4 and ok16):
    sys.exit(1)
