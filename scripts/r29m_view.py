"""Round 29 model strips: per item rows real/input, H3 s42, s2, Cosmos s42, s2, Wan s42, s2; frames 11 16 22 30 40 54 72 95."""
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project")
KS = (11, 16, 22, 30, 40, 54, 72, 95)
SW, SH = 288, 162


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def row(v, lab):
    im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[min(k, len(v) - 1)]).resize((SW, SH))) for k in KS], 1))
    d = ImageDraw.Draw(im); d.rectangle([0, 0, 7 * len(lab) + 8, 13], fill=(0, 0, 0)); d.text((3, 1), lab, fill=(255, 255, 0))
    return np.asarray(im)


(R / "runs/r29/mstrips").mkdir(exist_ok=True)
for ip in sorted((R / "runs/r28/inputs").iterdir()):
    p = ip.name
    if p.startswith("C_"):
        continue
    ref = read(ip / ("src.mp4" if p.startswith("A_") else "none.mp4"))
    rows = [row(ref, f"{p} real/input")]
    for name, d, tag in (("H3", "r28/h3", "f3"), ("Cosmos", "r29/cosmos", "cos"), ("Wan", "r29/wan", "wan")):
        for s in (42, 2):
            f = R / "runs" / d / f"{p}__{tag}_s{s}.npz"
            rows.append(row(np.load(f)["gen"] if f.exists() else np.full_like(ref, 60), f"{name} s{s}" + ("" if f.exists() else " missing")))
    Image.fromarray(np.concatenate(rows, 0)).save(R / "runs/r29/mstrips" / f"{p}.jpg", quality=78)
    print(p, flush=True)
