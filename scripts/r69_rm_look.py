"""Round 69 set R (no GPU): viewing sheets from the windows: per item frame 11 at 720 px with a grid labelled in 960x544
coordinates, next to 8 later frames, 4 items per image -> runs/r69/rm/look/look_<k>.jpg.
Usage (venv cosmos25): python r69_rm_look.py ITEM ..."""
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r69/rm"
KS = (15, 20, 28, 36, 48, 60, 75, 95)
S = 0.75


def read(p):
    with av.open(str(p)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def gridded(f):
    im = Image.fromarray(f).resize((720, 408), Image.BILINEAR)
    dr = ImageDraw.Draw(im)
    for x in range(0, 960, 40):
        dr.line([(x * S, 0), (x * S, 407)], fill=(255, 0, 0) if x % 200 == 0 else (255, 255, 0), width=1)
        if x % 80 == 0:
            dr.text((x * S + 2, 2), str(x), fill=(255, 0, 0))
    for y in range(0, 544, 40):
        dr.line([(0, y * S), (719, y * S)], fill=(255, 0, 0) if y % 200 == 0 else (255, 255, 0), width=1)
        if y % 80 == 0 and y:
            dr.text((2, y * S + 2), str(y), fill=(255, 0, 0))
    return im


def main():
    rows = []
    for it in sys.argv[1:]:
        v = read(O / "src" / it / "src.mp4")
        g = gridded(v[11])
        ImageDraw.Draw(g).rectangle([0, 392, 90, 407], fill=(0, 0, 0))
        ImageDraw.Draw(g).text((3, 394), f"{it} k11", fill=(0, 255, 255))
        ts = []
        for k in KS:
            t = Image.fromarray(v[k]).resize((180, 102), Image.BILINEAR)
            ImageDraw.Draw(t).text((2, 90), str(k), fill=(255, 255, 0))
            ts.append(np.asarray(t))
        right = np.concatenate([np.concatenate(ts[i:i + 2], 1) for i in range(0, 8, 2)], 0)
        rows.append(np.pad(np.concatenate([np.asarray(g), right], 1), ((0, 4), (0, 0), (0, 0)), constant_values=255))
    (O / "look").mkdir(exist_ok=True)
    for k in range(0, len(rows), 4):
        Image.fromarray(np.concatenate(rows[k:k + 4], 0)).save(O / "look" / f"look_{k // 4:02d}.jpg", quality=85)
    print("look done", len(rows))


if __name__ == "__main__":
    main()
