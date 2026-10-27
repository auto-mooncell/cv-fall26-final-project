"""Strip of held-out pseudo-pairs: rows cond (none) / target (physics) / each arm's saved generation, 5 frames from t_e.
Usage: heldout_strip.py OUT.jpg PAIR_STEM ARM [ARM ...]"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
out, stem, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
d = np.load(R / f"data/pairs_real/test_heldout/{stem}.npz")
te = int(d["t_e"])
ts = np.linspace(te, len(d["target"]) - 1, 5).round().astype(int)
vids = [("none", d["cond"]), ("physics", d["target"])]
vids += [(a, np.load(R / f"runs/r20_heldout/videos/{a}/{stem}_s42.npz")["gen"]) for a in arms]
rows = []
for name, v in vids:
    r = []
    for t in ts:
        p = Image.fromarray(v[t]).resize((240, 136))
        ImageDraw.Draw(p).text((3, 2), f"{name} {t}", fill=(255, 255, 0))
        r.append(np.array(p))
    rows.append(np.concatenate(r, 1))
Image.fromarray(np.concatenate(rows, 0)).save(out, quality=85)
