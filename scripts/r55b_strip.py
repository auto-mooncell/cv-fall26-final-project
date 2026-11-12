"""Round 55b stage 1 inspection sheet: 4 scenes (2 with the lowest and 2 with the highest B error), rows src / B / P / I / Bm,
frames 0, 20, 40, 60, 80, 95 at 256x144 -> runs/r55b/inspect_s1.jpg."""
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r55b"
B = R / "data/benchmarks/PCVE-RigidBench-full"
rc = json.load(open(O / "recon.json"))
order = sorted(rc["B"]["per_scene"], key=rc["B"]["per_scene"].get)
scenes = order[:2] + order[-2:]
FR = [0, 20, 40, 60, 80, 95]
TW, TH = 256, 144


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def row(v, label):
    r = np.concatenate([np.asarray(Image.fromarray(v[min(i, len(v) - 1)]).resize((TW, TH))) for i in FR], 1)
    im = Image.fromarray(r)
    ImageDraw.Draw(im).text((4, 4), label, fill=(255, 255, 0))
    return np.asarray(im)


rows = []
for sc in scenes:
    src = read(O / "inputs_B" / sc / "src.mp4")
    rows.append(row(src, f"{sc} src"))
    for a in ("B", "P", "I", "Bm"):
        g = np.load(O / f"h3_{a}" / f"{sc}__f1_s42.npz")["gen"]
        rows.append(row(g, f"{a} {rc[a]['per_scene'].get(sc, float('nan')):.0f}px"))
Image.fromarray(np.concatenate(rows, 0)).save(O / "inspect_s1.jpg", quality=85)
print(scenes)
