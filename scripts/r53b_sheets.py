"""Round 53b blind sheets: per D4 item, the 3 round-50b O clips and the 3 + 3 new P1 / P2 clips shuffled (rng 5353).
Rows: src, ed (the input H3 was given), then 1-9. Columns: full frames 11 and 95 (320x180), then a band along the
domino line (native 640 wide, rows 140-290 of 360) at frames 40, 65 and 95, so upright and fallen dominoes are
distinguishable. -> runs/r53b/blind/<item>.jpg, key runs/r53b/blind/key.json. Usage (cosmos25 + cv headless)."""
import json
import random
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r53b"
Y0, Y1 = 140, 290


def read(p):
    with av.open(str(p)) as c:
        v = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    return np.stack([np.asarray(Image.fromarray(f).resize((640, 360), Image.BICUBIC)) for f in v])


def row(v):
    g = lambda i: v[min(i, len(v) - 1)]  # noqa: E731
    full = [np.asarray(Image.fromarray(g(i)).resize((320, 180), Image.BICUBIC)) for i in (11, 95)]
    band = [np.asarray(Image.fromarray(g(i)[Y0:Y1]).resize((640, 180), Image.BICUBIC)) for i in (40, 65, 95)]
    return np.concatenate(full + band, 1)


def main():
    d = O / "blind"
    d.mkdir(parents=True, exist_ok=True)
    rng = random.Random(5353)
    key = {}
    for it in ["D4rm", "D4on"]:
        ks = [f"{a}_s{s}" for a in ("O", "P1", "P2") for s in (42, 2, 3)]
        rng.shuffle(ks)
        inp = R / "runs/r50b/inputs_O" / it
        rows = [("src", read(inp / "src.mp4")), ("ed", read(inp / "none.mp4"))]
        for i, k in enumerate(ks):
            a, s = k.split("_s")
            f = (R / "runs/r50b/h3_O" if a == "O" else O / f"h3_{a}") / f"{it}__f3_s{s}.npz"
            rows.append((str(i + 1), np.load(f)["gen"]))
            key[f"{it}|{i + 1}"] = k
        img = Image.fromarray(np.concatenate([row(v) for _, v in rows], 0))
        dr = ImageDraw.Draw(img)
        for j, (lab, _) in enumerate(rows):
            dr.rectangle([0, j * 180, 30, j * 180 + 16], fill=(0, 0, 0))
            dr.text((3, j * 180 + 2), lab, fill=(255, 255, 0))
        img.save(d / f"{it}.jpg", quality=90)
        print(it, flush=True)
    json.dump(key, open(d / "key.json", "w"), indent=1)


if __name__ == "__main__":
    main()
