"""check sheet for an inputs dir: per pair rows src / none at t_e-1, t_e, +12, +24, +40, +60, 95"""
import json, sys
from pathlib import Path
import av, numpy as np
from PIL import Image, ImageDraw
D = Path(sys.argv[1])
def rd(p, w=320, h=180):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24", width=w, height=h) for f in c.decode(video=0)])
rows = []
for d in sorted(x for x in D.iterdir() if (x / "none.mp4").exists()):
    te = json.load(open(d / "meta.json"))["t_e"]
    ts = [te - 1, te, te + 12, te + 24, te + 40, te + 60, 95]
    for name in ("src", "none"):
        v = rd(d / f"{name}.mp4")
        im = Image.fromarray(np.concatenate([v[min(t, len(v) - 1)] for t in ts], 1))
        dr = ImageDraw.Draw(im); dr.rectangle([0, 0, 300, 14], fill=(0, 0, 0)); dr.text((3, 2), f"{d.name} {name}", fill=(255, 255, 0))
        rows.append(np.asarray(im))
    rows.append(np.zeros((6, rows[-1].shape[1], 3), np.uint8))
Image.fromarray(np.concatenate(rows, 0)).save(sys.argv[2], quality=80)
print("ok")
