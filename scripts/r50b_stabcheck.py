"""Round 50b compensation check (no camera truth on real video): after `r50b_run.py frames`, show per window the frames
stabilised into frame-11 coordinates (0, 3, 6, 9, 11, 24, 48, 72, 95) with the item boxes drawn at their frame-11
position, and frame differences |stab_k - frame 11| for frames 0-11 inside each box ring (mean abs, 0-255).
-> runs/r50b/stab_check.jpg, runs/r50b/stab_check.json"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r50b"
sys.path.insert(0, str(R / "scripts"))
import r50_stab as ST  # noqa: E402

items = json.load(open(O / "items.json"))
SHOW = (0, 3, 6, 9, 11, 24, 48, 72, 95)
rows, res = [], {}
for w in ("C6", "T3", "D4"):
    it0 = [k for k, v in items.items() if v["src"].endswith("/" + w)]
    d = O / "edit" / it0[0]
    v, H = np.load(d / "src.npy"), np.load(d / "H.npy")
    st, ok = ST.stabilize(v, H)
    res[w] = {}
    for it in it0:
        x0, y0, x1, y1 = items[it]["box"]
        X0, Y0, X1, Y1 = max(0, x0 - 40), max(0, y0 - 40), min(960, x1 + 40), min(544, y1 + 40)
        ring = np.zeros((544, 960), bool)
        ring[Y0:Y1, X0:X1] = True
        ring[y0:y1, x0:x1] = False
        e = [float(np.abs(st[k].astype(np.float32) - v[11].astype(np.float32))[ring & ok[k]].mean()) for k in range(12)]
        res[w][it] = {"ring_mad_0_11": round(max(e), 1), "per_frame": [round(a, 1) for a in e]}
    tiles = []
    for k in SHOW:
        im = Image.fromarray(st[k])
        dr = ImageDraw.Draw(im)
        for it in it0:
            dr.rectangle(items[it]["box"], outline=(255, 0, 0), width=2)
            dr.text((items[it]["box"][0] + 3, items[it]["box"][1] + 3), it, fill=(255, 255, 0))
        dr.text((6, 6), f"{w} stabilised f{k}", fill=(255, 255, 0))
        tiles.append(np.asarray(im.resize((480, 272))))
    rows.append(np.concatenate(tiles, 1))
    print(w, res[w], flush=True)
Image.fromarray(np.concatenate(rows, 0)).save(O / "stab_check.jpg", quality=85)
json.dump(res, open(O / "stab_check.json", "w"), indent=1)
