"""Round 58g blind sheets (the 30 adds of 58f, arms C, PS from runs/r58f and CF from runs/r58g): per video the source row
plus the arms shuffled (rng 5863) as rows 1-3, 12 frames (linspace 0..80), in two halves of 6 frames; each half has a
full-frame block and a zoom block on the 58f track box (union over frames, padded 60 %, as r58f_sheets).
-> runs/r58g/blind58G/<nn>.jpg, key in blind58G/key.json (not opened before the labels are committed)."""
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import r58g_fg as G  # noqa: E402

FR = np.round(np.linspace(0, 80, 12)).astype(int)
TW, TH = 240, 136
ARMS = {"C": G.F / "C", "PS": G.F / "PS", "CF": G.O / "CF"}
D = G.O / "blind58G"


def zbox(vid, W=960, H=544):
    z = np.load(G.F / "tracks" / f"{vid}.npz")["mask"]
    m = np.unpackbits(z, axis=1)[:, :640 * 360].reshape(len(z), 360, 640).astype(bool)
    ys, xs = np.nonzero(m.any(0))
    sx, sy = W / 640, H / 360
    if len(xs):
        bx0, bx1, by0, by1 = xs.min() * sx, (xs.max() + 1) * sx, ys.min() * sy, (ys.max() + 1) * sy
    else:
        bx0, by0, bx1, by1 = 0, 0, W, H
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    w = min(W, max((bx1 - bx0) * 1.6, (by1 - by0) * 1.6 * W / H, 160))
    h = w * H / W
    x0, y0 = int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - h / 2, 0, H - h))
    return x0, y0, min(W, int(x0 + w)), min(H, int(y0 + h))


def main():
    D.mkdir(exist_ok=True)
    rng = random.Random(5863)
    its = json.load(open(G.F / "items.json"))
    key = {}
    for n, vid in enumerate(G.vids()):
        x0, y0, x1, y1 = zbox(vid)
        order = list(ARMS)
        rng.shuffle(order)
        key[vid] = order
        rows = [("src", np.load(G.F / "src" / f"{vid}.npy"))] + \
               [(str(i + 1), np.load(ARMS[a] / f"{vid}.npz")["gen"]) for i, a in enumerate(order)]
        blocks = []
        for half in (FR[:6], FR[6:]):
            full = [np.concatenate([np.asarray(Image.fromarray(v[i]).resize((TW, TH), Image.BILINEAR)) for i in half], 1)
                    for _, v in rows]
            zoom = [np.concatenate([np.asarray(Image.fromarray(v[i][y0:y1, x0:x1]).resize((TW, TH), Image.BICUBIC))
                                    for i in half], 1) for _, v in rows]
            blocks += [np.concatenate(full, 0), np.concatenate(zoom, 0)]
        sep = np.full((8, TW * 6, 3), 255, np.uint8)
        img = np.concatenate([np.full((20, TW * 6, 3), 0, np.uint8)] + sum([[b, sep] for b in blocks], [])[:-1], 0)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.text((4, 4), f"{n:02d} {its[vid]['prompt'][:150]}   frames {list(FR[:6])} / {list(FR[6:])}", fill=(255, 255, 0))
        y = 20
        for b in range(4):
            for r, (lab, _) in enumerate(rows):
                dr.rectangle([0, y + r * TH, 34, y + r * TH + 18], fill=(0, 0, 0))
                dr.text((3, y + r * TH + 3), lab, fill=(255, 255, 0))
            y += len(rows) * TH + 8
        im.save(D / f"{n:02d}.jpg", quality=88)
        print(n, vid, flush=True)
    json.dump(key, open(D / "key.json", "w"), indent=1)


if __name__ == "__main__":
    main()
