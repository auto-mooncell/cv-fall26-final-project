"""Round 56 blind sheets: per clip ORIGINAL, INPUT (edited frame 0), then VOID x3, S x3, L x3 shuffled under letters A-I
(key runs/r56/blind_key.json, rng 5656, not opened before labels), 8 frames each over the first 4 s (spinner: 2.7 s), and
the pre-registered expected outcome. -> runs/r56/blind/sheet_<clip>.jpg. Usage (cosmos25 + cv headless)."""
import json
import random
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import r56  # noqa: E402

O = {"BigBen": "the tower and its reflection in the river are gone; the water stays calm",
     "ducky-float": "no press ever comes down; the duck floats undeformed",
     "lime": "no glass; the lime slice falls onto the table and lies there",
     "moving_ball": "no duck; the ball rolls on through where the duck stood and off the table edge",
     "pillow": "no kettlebell; both pillows keep their shape, not pressed down",
     "spinner": "no hands; the two tops keep spinning on their own, nobody picks them up"}
END = {"spinner": 63}


def path(c, m, s):
    return r56.O / ("void" if m == "VOID" else f"h3_{m}") / (f"{c}__s{s}.npz" if m == "VOID" else f"{c}__f1_s{s}.npz")


def row(v, lab, end):
    ks = np.round(np.linspace(0, end, 8)).astype(int)
    im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[k]).resize((320, 180), Image.BILINEAR)) for k in ks], 1))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
    d.text((3, 2), lab, fill=(255, 255, 0))
    return np.asarray(im)


def main():
    rng = random.Random(5656)
    key = {}
    for c in r56.CLIPS:
        cl = [(m, s) for m in ("VOID", "S", "L") for s in r56.SEEDS]
        rng.shuffle(cl)
        key[c] = {chr(65 + j): f"{m}_s{s}" for j, (m, s) in enumerate(cl)}
    kp = r56.O / "blind_key.json"
    if not kp.exists():
        json.dump(key, open(kp, "w"), indent=1)
    (r56.O / "blind").mkdir(exist_ok=True)
    for c in r56.CLIPS:
        if not all(path(c, *key[c][L].split("_s")).exists() for L in key[c]):
            print("skip (clips missing)", c, flush=True)
            continue
        end = END.get(c, 95)
        rows = [row(r56.src(c), f"{c} ORIGINAL", end)]
        n = r56.read(r56.O / "inputs_L" / c / "none.mp4")
        rows.append(row(n, "INPUT (edited frame 0 is what H3 gets)", end))
        for L in sorted(key[c]):
            m, s = key[c][L].split("_s")
            rows.append(row(np.load(path(c, m, s))["gen"], L, end))
        t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill(f"expected: {O[c]}  (frames 0..{end} of 96, 24 fps)", 200),
                                         fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(r56.O / "blind" / f"sheet_{c}.jpg", quality=82)
        print("sheet", c, flush=True)


if __name__ == "__main__":
    main()
