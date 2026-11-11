"""Blind close-up for one round-52b sheet: rows src, 1-5 (same shuffle as r52b_sheets), frames 24/40/56/72/80, crop box
in 960x544 coords. Usage: r52b_crop.py <nn> x0 y0 x1 y1 -> runs/r52/blind52b/<nn>_crop.jpg"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402

n = int(sys.argv[1])
x0, y0, x1, y1 = map(int, sys.argv[2:6])
vid = sorted(v for v, it in C.items().items() if it["cat"] == "local_remove")[n]
order = json.load(open(C.O / "blind52b" / "key.json"))[vid]
vs = [C.src(vid)] + [np.load(C.O / a / f"{vid}.npz")["gen"] for a in order]
tw = 288
th = round(tw * (y1 - y0) / (x1 - x0))
rows = [np.concatenate([np.asarray(Image.fromarray(v[i][y0:y1, x0:x1]).resize((tw, th), Image.BICUBIC))
                        for i in (24, 40, 56, 72, 80)], 1) for v in vs]
sep = np.full((4, tw * 5, 3), 255, np.uint8)
Image.fromarray(np.concatenate(sum([[r, sep] for r in rows], []), 0)).save(C.O / "blind52b" / f"{n:02d}_crop.jpg", quality=90)
print("ok", vid)
