#!/usr/bin/env python3
"""Distinct per-recipe banner generator (1600x900 webp).
Smooth gradient only, chrome-ring hero right (cx=1240, r=240 - clear of text),
left text stack: title / specific subtitle / hardware / measured line.
Byline bottom-left. Usage: banner_gen.py <slug>  (writes <slug>/banner.webp)
Refuse unknown slugs - specs are hand-curated from each README's MEASURED section.
"""
import sys, os
from PIL import Image, ImageDraw, ImageFont

SLUGS = {
 "medgemma2-26b-a4b-ablit-basalt-rtx-pro-6000": dict(
   title="MedGemma-2 26B A4B", sub="Abliterated — Basalt NVFP4 drafter",
   hw="on RTX PRO 6000 Blackwell · sm_120", metric="384 tok/s greedy (drafter, measured)",
   byline="by GSGun — derived from google/medgemma-2-26B-A4B-it weights (HAI-DEF) · docs Apache-2.0",
   c1=(18,42,52), c2=(8,18,38), accent=(45,212,168)),
 "medgemma2-26b-a4b-derisked-basalt-rtx-pro-6000": dict(
   title="MedGemma-2 26B A4B", sub="Derisked — Basalt NVFP4 drafter",
   hw="on RTX PRO 6000 Blackwell · sm_120", metric="410 tok/s greedy · JSON 25/25 (measured)",
   byline="by GSGun — pristine BF16 re-encode of google/medgemma-2-26B-A4B-it (HAI-DEF) · docs Apache-2.0",
   c1=(16,48,44), c2=(8,16,36), accent=(52,211,153)),
 "medgemma2-26b-lowkl-nvfp4-rtx-pro-6000": dict(
   title="MedGemma-2 26B A4B", sub="Abliterated Low-KL — NVFP4",
   hw="on RTX PRO 6000 Blackwell · sm_120", metric="KL cap ≤0.15 · clinical gate 3/3 PASS",
   byline="by GSGun — derived from google/medgemma-2-26B-A4B-it weights (HAI-DEF) · docs Apache-2.0",
   c1=(22,38,58), c2=(10,14,34), accent=(56,189,248)),
 "medgemma2-26b-nvfp4-rtx-pro-6000": dict(
   title="MedGemma-2 26B A4B", sub="Abliterated — NVFP4 (SGLang)",
   hw="on RTX PRO 6000 Blackwell · sm_120", metric="215 tok/s prose · 216 tok/s JSON (measured)",
   byline="by GSGun — derived from google/medgemma-2-26B-A4B-it weights (HAI-DEF) · docs Apache-2.0",
   c1=(30,28,52), c2=(12,10,30), accent=(167,139,250)),
 "muse-glimmer-1.5-derisked-nvfp4-rtx-spark": dict(
   title="Muse-Glimmer 1.5 30B", sub="Derisked NVFP4 — DFlash-2 + vision",
   hw="on RTX Spark N1X (GB10) · sm_121", metric="23–47 tok/s single-stream (measured)",
   byline="by GSGun — modified from MiaAI-Lab Muse-Glimmer-1.5 recipe (Apache-2.0)",
   c1=(42,28,52), c2=(18,10,34), accent=(217,70,239)),
 "muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000": dict(
   title="Muse-Glimmer 1.5 30B", sub="QAD8-BF16STE3 — Basalt fork",
   hw="on RTX PRO 6000 Blackwell · sm_120", metric="4k prefill 15,391 tok/s (measured)",
   byline="by GSGun — re-encode of Blackfrost-Research Muse-Glimmer-1.5-30B-DERISKED (Apache-2.0)",
   c1=(52,30,40), c2=(22,10,26), accent=(244,114,182)),
 "nemochonk-flash-422b-exl3-3.0bpw-2x-dgx-spark-tp2": dict(
   title="NemoChonk-Flash 422B", sub="EXL3 3.0 bpw — TP=2 warpgrid",
   hw="on 2× DGX Spark (GB10) · sm_121a", metric="44.1 tok/s decode, MTP k=3 (measured)",
   byline="by GSGun — serving MiaAI-Lab NemoChonk-Flash-422B EXL3 (upstream weights)",
   c1=(18,42,34), c2=(8,20,22), accent=(52,211,153)),
 "orion-dual-resident-cyberfrost-medgemma2": dict(
   title="Dual-Resident Orion", sub="Cyber-Frost 35B FP8 + MedGemma-2 26B",
   hw="on RTX PRO 6000 Blackwell · sm_120", metric="384K×6 FP8 KV + 128K×4 clinical/vision",
   byline="by GSGun — dual-resident deployment on orion",
   c1=(24,32,54), c2=(10,12,30), accent=(251,146,60)),
 "qwen38-27b-2x-dgx-spark-tp2": dict(
   title="Qwen3.8-27B TP=2", sub="8-bit hybrid · DFlash2 · 1M pooled KV",
   hw="on 2× DGX Spark (GB10) · 200GbE RoCEv2", metric="Code 1-req 94.0 tok/s · prefill 1,447 tok/s (measured)",
   byline="by GSGun — own build (boot91)",
   c1=(20,44,44), c2=(8,18,28), accent=(45,212,168)),
 "qwen4-35b-fp8-rtx-pro-6000": dict(
   title="Cyber-Frost 35B FP8", sub="TensorFold — FP8 KV, 384K ctx",
   hw="on RTX PRO 6000 Blackwell · sm_120", metric="362 tok/s prose · 383 code (measured, 384K)",
   byline="by GSGun — modified from MiaAI-Lab Qwen4-35B-FP8 recipe (Apache-2.0)",
   c1=(44,32,16), c2=(20,12,10), accent=(251,146,60)),
}

def font(sz, bold=False):
    paths = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    for p in paths:
        if os.path.exists(p): return ImageFont.truetype(p, sz)
    return ImageFont.load_default()

def make(spec, out):
    W,H=1600,900
    img=Image.new("RGB",(W,H), spec["c1"])
    px=img.load()
    for y in range(H):
        t=y/(H-1)
        for x in range(W):
            # vertical gradient only, slight diagonal darkening
            f=t*0.85 + (x/W)*0.15
            px[x,y]=tuple(int(spec["c1"][i]*(1-f)+spec["c2"][i]*f) for i in range(3))
    d=ImageDraw.Draw(img, "RGBA")
    # chrome ring hero: concentric annuli, cx 1240 r 240
    cx,cy,R=1240,450,240
    for r in range(R,0,-6):
        # alternate dark / pale ring, brighter near outer edge
        if r%24<12:
            col=(90,105,130,255)
        else:
            col=(28,36,52,255)
        d.ellipse([cx-r,cy-r,cx+r,cy+r], fill=col)
    # specular highlight: small pale arc top-left of ring
    d.arc([cx-R,cy-R,cx+R,cy+R], start=150, end=210, fill=(220,235,255,220), width=6)
    d.ellipse([cx-18,cy-18,cx+18,cy+18], fill=spec["accent"])
    d.ellipse([cx-34,cy-34,cx+34,cy+34], outline=(200,220,255,160), width=3)
    # text stack left, x=80
    x0=80
    d.text((x0,260), spec["title"], font=font(62,True), fill=(255,255,255,255))
    d.text((x0,335), spec["sub"], font=font(40,True), fill=spec["accent"]+(255,))
    d.text((x0,395), spec["hw"], font=font(30), fill=(180,200,220,255))
    d.text((x0,440), spec["metric"], font=font(28), fill=(170,190,210,255))
    d.line([x0,485,x0+360,485], fill=spec["accent"]+(200,), width=3)
    d.text((x0,825), spec["byline"], font=font(20), fill=(150,170,195,255))
    img.save(out, "WEBP", quality=92)
    print("wrote", out)

if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in SLUGS:
        print("usage: banner_gen.py <slug>"); sys.exit(2)
    out=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), sys.argv[1], "banner.webp")
    make(SLUGS[sys.argv[1]], out)
