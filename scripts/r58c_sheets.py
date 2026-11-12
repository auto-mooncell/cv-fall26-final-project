"""Round 58 add-subset sheets (round 58b + 58c arms): per addcam video, the source row plus K, A, B shuffled
(rng 5859) as rows 1-2, 6 frames each; the upper block is the full frame, the lower block a zoom on the object's track box
(union over frames, padded 60 %). -> runs/r58/blind58C/<nn>.jpg, key in runs/r58/blind58/key.json (not opened before labels).
Run with R52_RUN=runs/r58."""
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402
import r51_common as C51  # noqa: E402

FR = [0, 16, 32, 48, 64, 80]
TW, TH = 240, 136
ARMS = sys.argv[1:] or ["K", "A", "S", "I", "F90", "I50", "I85", "D30", "D10", "V95"]
D = C.O / "blind58C"


def tiles(v, box):
    x0, y0, x1, y1 = box
    full = [np.asarray(Image.fromarray(v[i]).resize((TW, TH), Image.BILINEAR)) for i in FR]
    zoom = [np.asarray(Image.fromarray(v[i][y0:y1, x0:x1]).resize((TW, TH), Image.BICUBIC)) for i in FR]
    return np.concatenate(full, 1), np.concatenate(zoom, 1)


def main():
    D.mkdir(exist_ok=True)
    rng = random.Random(5860)
    key = {}
    its = C.items()
    for n, vid in enumerate(v for v in sorted(its) if its[v]["sub"] == "addcam"):
        ours = "A" if its[vid]["sub"] == "addcam" else "M"
        m = C51.unpack(np.load(C.O / "tracks" / f"{vid}.npz")["mask"])
        ys, xs = np.nonzero(m.any(0))
        sx, sy = C.W / m.shape[2], C.H / m.shape[1]
        if len(xs):
            bx0, bx1, by0, by1 = xs.min() * sx, (xs.max() + 1) * sx, ys.min() * sy, (ys.max() + 1) * sy
        else:
            bx0, by0, bx1, by1 = 0, 0, C.W, C.H
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        w = min(C.W, max((bx1 - bx0) * 1.6, (by1 - by0) * 1.6 * C.W / C.H, 160))
        h = w * C.H / C.W
        x0, y0 = int(np.clip(cx - w / 2, 0, C.W - w)), int(np.clip(cy - h / 2, 0, C.H - h))
        box = (x0, y0, min(C.W, int(x0 + w)), min(C.H, int(y0 + h)))
        order = list(ARMS)
        rng.shuffle(order)
        key[vid] = order
        rows = [("src", C.src(vid))] + [(str(i + 1), np.load(C.O / a / f"{vid}.npz")["gen"]) for i, a in enumerate(order)]
        tl = [(lab, *tiles(v, box)) for lab, v in rows]
        img = np.concatenate([t[1] for t in tl] + [np.full((8, TW * 6, 3), 255, np.uint8)] + [t[2] for t in tl], 0)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        for blk in range(2):
            for r, (lab, _, _) in enumerate(tl):
                y = blk * (len(tl) * TH + 8) + r * TH
                dr.rectangle([0, y, 34, y + 18], fill=(0, 0, 0))
                dr.text((3, y + 3), lab, fill=(255, 255, 0))
        dr.text((40, 3), f"{n:02d} {its[vid]['prompt'][:150]}", fill=(255, 255, 0))
        im.save(D / f"{n:02d}.jpg", quality=88)
        print(n, vid, flush=True)
    json.dump(key, open(D / "key.json", "w"), indent=1)


if __name__ == "__main__":
    main()
