#!/usr/bin/env python3
"""Composite a generated background into a 1600x900 banner.
Usage: composite.py <bg_image> <slug>  -> writes <slug>/banner.webp in repo.
Text specs are the same hand-curated set as tools/banner_gen.py."""
import sys, os
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.expanduser('~/.hermes/cache/scratch/LLMRecipes/tools'))
# import spec dict without running main
import importlib.util
specmod={}
src=open(os.path.expanduser('~/.hermes/cache/scratch/LLMRecipes/tools/banner_gen.py')).read()
# extract SLUGS dict by exec'ing only up to 'def font'
pre=src.split('def font')[0]
ns={}; exec(pre, ns); SLUGS=ns['SLUGS']

def font(sz, bold=False):
    p="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(p, sz)

def make(bg_path, slug):
    spec=SLUGS[slug]
    bg=Image.open(bg_path).convert('RGB')
    # Resize bg to fill 1600x900 (crop center)
    W,H=1600,900
    bg=bg.resize((W,H))
    img=bg
    # Left scrim: black alpha gradient, strongest at left
    scrim=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(scrim)
    for x in range(0,900):
        a=int(200*(1-x/900)**1.5)
        d.line([(x,0),(x,H)], fill=(0,0,0,a))
    img=Image.alpha_composite(img.convert('RGBA'), scrim).convert('RGB')
    d=ImageDraw.Draw(img)
    # text stack, same geometry as v1 but no ring
    d.text((80,260), spec['title'], font=font(62,True), fill=(255,255,255))
    d.text((80,335), spec['sub'], font=font(40,True), fill=spec['accent']+(255,) if isinstance(spec['accent'],tuple) else spec['accent'])
    d.text((80,395), spec['hw'], font=font(30), fill=(200,215,230))
    d.text((80,440), spec['metric'], font=font(28), fill=(200,215,230))
    d.line([80,485,440,485], fill=(255,255,255), width=3)
    d.text((80,825), spec['byline'], font=font(20), fill=(200,215,230))
    out=os.path.join(os.path.expanduser('~/.hermes/cache/scratch/LLMRecipes'), slug, 'banner.webp')
    img.save(out,'WEBP',quality=92); print('wrote', out)

if __name__=='__main__':
    if len(sys.argv)!=3: print('usage: composite.py <bg> <slug>'); sys.exit(2)
    make(sys.argv[1], sys.argv[2])
