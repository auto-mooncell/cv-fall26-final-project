"""Round 53 blind sheets. Per item, the 12 H3 clips (L, KR, EF, KE x seeds 42/2/3) and the 18 baseline clips (VOID,
MiniMax, Kiwi, VACE, Lucy, StreamEdit x 3) are shuffled together (rng 5353) and split into 3 sheets of 10 rows.
Each row: 6 frames (11, 28, 45, 62, 79, 95) zoomed on the chain, then the last frame in full. The two top rows are the
source (src) and the edited input H3 was given (ed). -> runs/r53/blind/<item>_<k>.jpg, key runs/r53/blind/key.json."""
import json
import random
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r53"
ITEMS = ["Q35rm", "Q35null", "Q56rm", "Q56null", "P141rm"]
ARMS = ["L", "KR", "EF", "KE"]
BASE = ["void", "minimax", "kiwi", "vace", "lucy", "streamedit"]
SEEDS = [42, 2, 3]
FR = [11, 28, 45, 62, 79, 95]
ZOOM = {"Q35": (150, 150, 750, 490), "Q56": (340, 160, 830, 438), "P141": (520, 150, 960, 400)}  # 960x544 coords
TW, TH = 240, 136


def read(p):
    with av.open(str(p)) as c:
        v = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    return np.stack([np.asarray(Image.fromarray(f).resize((640, 360), Image.BICUBIC)) for f in v])


def clip(it, k):
    if k in ARMS or "_" in k:
        a, s = k.split("_s")
        return np.load(O / f"h3_{a}" / f"{it}__{a}_s{s}.npz")["gen"]
    m, s = k.split("|")
    pre = "r49_" if it == "P141rm" else "r53_"
    return np.load(R / "runs/r51" / m / f"{pre}{it}__s{s}.npz")["gen"]


def row(v, z):
    x0, y0, x1, y1 = [round(c * 640 / 960) if i % 2 == 0 else round(c * 360 / 544) for i, c in enumerate(z)]
    t = [np.asarray(Image.fromarray(v[min(i, len(v) - 1)][y0:y1, x0:x1]).resize((TW, TH), Image.BICUBIC)) for i in FR]
    t.append(np.asarray(Image.fromarray(v[min(95, len(v) - 1)]).resize((TW, TH), Image.BILINEAR)))
    return np.concatenate(t, 1)


def main():
    d = O / "blind"
    d.mkdir(exist_ok=True)
    rng = random.Random(5353)
    key = {}
    for it in ITEMS:
        z = ZOOM[it[:4] if it.startswith("P141") else it[:3]]
        inp = (R / "runs/r49/inputs_L/P141rm") if it == "P141rm" else (O / "inputs_L" / it)
        top = [("src", read(inp / "src.mp4")), ("ed", read(inp / "none.mp4"))]
        ks = [f"{a}_s{s}" for a in ARMS for s in SEEDS] + [f"{m}|{s}" for m in BASE for s in SEEDS]
        rng.shuffle(ks)
        for j in range(3):
            part = ks[j * 10:(j + 1) * 10]
            rows = top + [(str(j * 10 + i + 1), clip(it, k)) for i, k in enumerate(part)]
            img = Image.fromarray(np.concatenate([row(v, z) for _, v in rows], 0))
            dr = ImageDraw.Draw(img)
            for r, (lab, _) in enumerate(rows):
                dr.rectangle([0, r * TH, 30, r * TH + 16], fill=(0, 0, 0))
                dr.text((3, r * TH + 2), lab, fill=(255, 255, 0))
            img.save(d / f"{it}_{j}.jpg", quality=88)
            for i, k in enumerate(part):
                key[f"{it}|{j * 10 + i + 1}"] = k
            print(it, j, flush=True)
    json.dump(key, open(d / "key.json", "w"), indent=1)


if __name__ == "__main__":
    main()
