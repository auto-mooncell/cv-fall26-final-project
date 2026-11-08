"""Round 40 blind sheets: one item per sheet: the edited input row, then the 9 H3 clips (S / PF / O x seeds 42 2 3)
shuffled A-I, with the pre-registered expected outcome printed. Key runs/r40/blind_key.json.
-> runs/r40/blind/sheet_<W>.jpg"""
import json
import random
import sys
import textwrap
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r40"
sys.path.insert(0, str(R / "scripts"))
import r40_run as RR  # noqa: E402

KS = (0, 11, 20, 32, 48, 64, 80, 95)


def row(v, lab):
    im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[min(k, len(v) - 1)]).resize((240, 136))) for k in KS], 1))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
    d.text((3, 2), lab, fill=(255, 255, 0))
    return np.asarray(im)


def main():
    (O / "blind").mkdir(exist_ok=True)
    rng = random.Random(40)
    key = {}
    for w, (clip, _, ptxt, *_rest) in RR.W.items():
        exp = RR.W[w][5]
        with av.open(str(O / "edit" / w / "none.mp4")) as c:
            inp = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        clips = [(a, s) for a in ("S", "PF", "O") for s in (42, 2, 3)]
        rng.shuffle(clips)
        key[w] = {chr(65 + i): f"{a}_s{s}" for i, (a, s) in enumerate(clips)}
        rows = [row(inp, f"{w} INPUT (edit: {ptxt[:60]})")]
        for i, (a, s) in enumerate(clips):
            rows.append(row(np.load(O / f"h3_{a}" / f"{w}__f3_s{s}.npz")["gen"], chr(65 + i)))
        txt = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(txt).multiline_text((4, 2), textwrap.fill("expected: " + exp, 260), fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rows + [np.asarray(txt)], 0)).save(O / "blind" / f"sheet_{w}.jpg", quality=80)
    json.dump(key, open(O / "blind_key.json", "w"), indent=1)
    print("sheets done")


if __name__ == "__main__":
    main()
