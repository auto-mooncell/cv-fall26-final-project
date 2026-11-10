"""Round 50a blind sheets (r49_sheets adapted): the full sheet shows the clips as rendered (camera moving); the zoom sheet is
cut from frames stabilised into frame-11 coordinates (r50_stab.camera run on each clip itself), so the crop follows the scene.
Round 49 blind sheets (r48_sheets adapted: arms S / L / O; zoom centre = added object for inserts, a fixed centre for removals)
Round 48 blind sheets (stage B), round-47 tools adapted: per item a full sheet (ORIGINAL, INPUT, 9 clips S / PF4 / O x
seeds 42 2 3 shuffled A-I, expected outcome) and a zoom sheet (300x200 crop around the added object, frames 11,
k0-6..k0+36 step 6, 95). Key runs/r48/blind_key.json (do not open before labels are written). Items whose 9 clips are not
all rendered yet are skipped (the key is the same on every run). -> runs/r48/blind/{sheet,zoom}_<item>.jpg"""
import json
import os
import random
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r50"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402  (read)
import r40_strips as S  # noqa: E402  (row)
import r48_run as R48  # noqa: E402  (added_mask)
import r50_frames as F  # noqa: E402  (to_frame)
import r50_stab as ST  # noqa: E402  (camera, stabilize)
ITEMS = json.load(open(O / "items.json"))
# removals: zoom centre and event frame, set from the original path sheets before any clip
ZC49 = {"P141rm": (740, 320, 28), "P141null": (700, 330, 28), "P130rm": (570, 290, 22), "P40null": (517, 300, 20)}
ZC = {}
for _it, (_x, _y, _k) in ZC49.items():   # round-49 centres mapped into the round-50 frame 11
    _cam = json.load(open(R / ITEMS[_it]["src"] / "cam.json"))
    _a, _b = F.to_frame(_cam, 11, _x, _y)
    ZC[_it] = (int(round(_a)), int(round(_b)), _k)

CLIPS = [(a, s) for a in ("S", "L", "O") for s in (42, 2, 3)]


def key_all():
    rng = random.Random(5050)
    key = {}
    for it in ITEMS:
        c = list(CLIPS)
        rng.shuffle(c)
        key[it] = {chr(65 + i): f"{a}_s{s}" for i, (a, s) in enumerate(c)}
    return key


def gen(it, a, s):
    return np.load(O / f"h3_{a}" / f"{it}__f3_s{s}.npz")["gen"]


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
        k0 = c["k"] if c["k"] is not None else (c["frames"][0][0] if c["frames"] else v.get("kstar", 20))
    x0, y0 = int(np.clip(cx - 150, 0, 960 - 300)), int(np.clip(cy - 100, 0, 544 - 200))
    ks = [11] + [int(np.clip(k0 - 6 + 6 * j, 12, 94)) for j in range(8)] + [95]

    def row(fv, lab):
        im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(fv[min(k, len(fv) - 1)]).resize((960, 544)))
                                             [y0:y0 + 200, x0:x0 + 300] for k in ks], 1))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
        d.text((3, 2), lab, fill=(255, 255, 0))
        return np.asarray(im)

    Hs = np.load(O / "edit" / it / "H.npy")
    def stab(fv, H=None):
        if fv.shape[1:3] != (544, 960):
            fv = np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BILINEAR)) for f in fv])
        return ST.stabilize(fv, ST.camera(fv) if H is None else H)[0]
    rows = [row(stab(R37.read(R / v["src"] / "src.mp4"), Hs), f"{it} ORIGINAL"),
            row(stab(R37.read(O / "edit" / it / "none.mp4"), Hs), "INPUT")]
    for L in sorted(key):
        a, s = key[L].split("_s")
        rows.append(row(stab(gen(it, a, s)), L))
    hdr = Image.new("RGB", (rows[0].shape[1], 16), (20, 20, 20))
    ImageDraw.Draw(hdr).text((4, 2), "frames " + " ".join(map(str, ks)), fill=(0, 255, 255))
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
