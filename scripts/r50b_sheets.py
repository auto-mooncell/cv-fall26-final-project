"""Round 50b blind sheets (r50_sheets adapted to real handheld clips): per item a full sheet (ORIGINAL, INPUT, the 9
clips S / L / O x seeds 42 2 3 shuffled A-I, expected outcome) and a zoom sheet (300x200 crop, frames 11, k0-6..k0+36
step 6, 95). On real footage the camera pans far past the frame-11 view (D4), so the zoom crop is not cut from
stabilised frames: it follows the frame-11 point through each clip with that clip's own camera estimate
(r50_stab.camera; the original and the input use the input's H). Removal centres and event frames are set from the
original path sheets before any clip. Key runs/r50b/blind_key.json (rng 5051; do not open before labels are written).
-> runs/r50b/blind/{sheet,zoom}_<item>.jpg. Usage (cosmos25 + cv headless): [ONLY="it .."] python r50b_sheets.py"""
import json
import os
import random
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r50b"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402  (read)
import r40_strips as S  # noqa: E402  (row)
import r48_run as R48  # noqa: E402  (added_mask)
import r50_stab as ST  # noqa: E402  (camera)

ITEMS = json.load(open(O / "items.json"))
ZC = {"T3rm": (880, 470, 60), "D4rm": (685, 326, 30), "C6null": (870, 450, 50), "T3null": (150, 290, 50)}
CLIPS = [(a, s) for a in ("S", "L", "O") for s in (42, 2, 3)]


def key_all():
    rng = random.Random(5051)
    key = {}
    for it in ITEMS:
        c = list(CLIPS)
        rng.shuffle(c)
        key[it] = {chr(65 + i): f"{a}_s{s}" for i, (a, s) in enumerate(c)}
    return key


def gen(it, a, s):
    v = np.load(O / f"h3_{a}" / f"{it}__f3_s{s}.npz")["gen"]
    if v.shape[1:3] != (544, 960):
        v = np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BILINEAR)) for f in v])
    return v


def full(it, v, key):
    rows = [S.row(R37.read(R / v["src"] / "src.mp4"), f"{it} ORIGINAL"),
            S.row(R37.read(O / "edit" / it / "none.mp4"), f"{it} INPUT ({v['side']})")]
    for L in sorted(key):
        a, s = key[L].split("_s")
        rows.append(S.row(gen(it, a, s), L))
    t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
    ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill("expected: " + v["O"], 260), fill=(0, 255, 255))
    Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(O / "blind" / f"sheet_{it}.jpg", quality=80)


def zoom(it, v, key, c):
    if it in ZC:
        cx, cy, k0 = ZC[it]
    else:
        m = R48.added_mask(O / "edit" / it)
        ys, xs = np.nonzero(m)
        cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
        k0 = c["k"] if c and c["k"] is not None else (c["frames"][0][0] if c and c["frames"] else v.get("kstar", 20))
    ks = [11] + [int(np.clip(k0 - 6 + 6 * j, 12, 94)) for j in range(8)] + [95]

    def row(fv, H, lab):
        tiles = []
        for k in ks:
            p = H[k] @ np.array([cx, cy, 1.0])
            x, y = p[0] / p[2], p[1] / p[2]
            x0, y0 = int(np.clip(x - 150, 0, 960 - 300)), int(np.clip(y - 100, 0, 544 - 200))
            tiles.append(fv[min(k, len(fv) - 1)][y0:y0 + 200, x0:x0 + 300])
        im = Image.fromarray(np.concatenate(tiles, 1))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
        d.text((3, 2), lab, fill=(255, 255, 0))
        return np.asarray(im)

    Hs = np.load(O / "edit" / it / "H.npy")
    rows = [row(R37.read(R / v["src"] / "src.mp4"), Hs, f"{it} ORIGINAL"),
            row(R37.read(O / "edit" / it / "none.mp4"), Hs, "INPUT")]
    for L in sorted(key):
        a, s = key[L].split("_s")
        fv = gen(it, a, s)
        rows.append(row(fv, ST.camera(fv), L))
    hdr = Image.new("RGB", (rows[0].shape[1], 16), (20, 20, 20))
    ImageDraw.Draw(hdr).text((4, 2), "frames " + " ".join(map(str, ks)) + " (crop follows the frame-11 point)",
                             fill=(0, 255, 255))
    Image.fromarray(np.concatenate([np.asarray(hdr)] + rows, 0)).save(O / "blind" / f"zoom_{it}.jpg", quality=85)
    return ks


def main():
    (O / "blind").mkdir(exist_ok=True)
    key = key_all()
    json.dump(key, open(O / "blind_key.json", "w"), indent=1)
    ct = json.load(open(O / "contact.json"))
    only = os.environ.get("ONLY", "").split()
    for it, v in ITEMS.items():
        if only and it not in only:
            continue
        if not all((O / f"h3_{a}" / f"{it}__f3_s{s}.npz").exists() for a, s in CLIPS):
            print("skip (clips missing)", it, flush=True)
            continue
        full(it, v, key[it])
        print("sheet", it, "zoom", zoom(it, v, key[it], ct.get(it)), flush=True)


if __name__ == "__main__":
    main()
