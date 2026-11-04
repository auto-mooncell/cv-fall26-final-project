import json, sys
from pathlib import Path
import av, numpy as np
from PIL import Image, ImageDraw
R = Path(sys.argv[2] if len(sys.argv) > 2 else "/path/to/project/runs/r25/inputs")
def rd(p, w=400, h=225):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24", width=w, height=h) for f in c.decode(video=0)])
rows = []
for d in sorted(R.iterdir()):
    te = json.load(open(d / "meta.json"))["t_e"]
    ts = [te, te + 12, te + 24, te + 40, te + 60, 95]
    for name in ("none", "physics", "learned"):
        v = rd(d / f"{name}.mp4")
        r = np.concatenate([v[min(t, len(v) - 1)] for t in ts], 1)
        im = Image.fromarray(r.copy()); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 420, 18], fill=(0, 0, 0)); dr.text((4, 3), f"{d.name}  {name}  frames {ts}", fill=(255, 255, 0))
        rows.append(np.asarray(im))
    rows.append(np.zeros((8, rows[-1].shape[1], 3), np.uint8))
Image.fromarray(np.concatenate(rows, 0)).save(sys.argv[1], quality=85)
