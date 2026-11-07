"""Round 37: blind labelling sheets. Per item: row 0 = the edited input (none.mp4, pinned frames are real), then the 4 H3
clips (S s42, S s2, SP s42, SP s2) in a shuffled order labelled A-D (key in runs/r37/blind_key.json, not opened before
labels are written). No prompt is shown (it would reveal the arm); the expected outcome (pre-registered) is printed.
Frames 0 11 20 32 48 64 80 95. -> runs/r37/blind/sheet_<k>.jpg (2 items per sheet). Round 37b: r37_strips.py S,SP,O _b -> runs/r37/blind_b, blind_key_b.json."""
import json
import sys
import random
import textwrap
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r37"
KS = (0, 11, 20, 32, 48, 64, 80, 95)
W, H = 240, 135
EXP = {
    "E1": "edit: domino in the gap. expected: the whole row falls, including the four on the left",
    "E2": "edit: pillow under the mug. expected: mug lands on the pillow, does not break",
    "E3": "edit: box at the right end of the table. expected: ball hits the box, stops/bounces back, does not roll off",
    "E4": "edit: sand removed. expected: ball hits the bare table and bounces",
    "E5": "edit: ramp + blue block removed. expected: ball rolls on to the right and out of view",
    "E6": "edit: red left leg removed. expected: on release, blue top tips left, pink block falls with it",
    "E7": "edit: green box removed. expected: ball rolls on to the right and out of view",
    "E8": "edit: block in the grey ball's lane. expected: grey ball hits block, stops/bounces back; brown ball unaffected",
}


def row(v, lab):
    im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[min(k, len(v) - 1)]).resize((W, H))) for k in KS], 1))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
    d.text((3, 2), lab, fill=(255, 255, 0))
    return np.asarray(im)


def main(arms=("S", "SP"), tag=""):
    out = O / ("blind" + tag)
    out.mkdir(parents=True, exist_ok=True)
    key, blocks = {}, []
    rng = random.Random(37 + len(tag))
    for e in sorted(EXP):
        with av.open(str(O / "edit" / e / "none.mp4")) as c:
            inp = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        clips = [(a, s) for a in arms for s in (42, 2) if (O / f"h3_{a}" / f"{e}__f3_s{s}.npz").exists()]
        rng.shuffle(clips)
        key[e] = {chr(65 + i): f"{a}_s{s}" for i, (a, s) in enumerate(clips)}
        rows = [row(inp, f"{e} INPUT")]
        for i, (a, s) in enumerate(clips):
            rows.append(row(np.load(O / f"h3_{a}" / f"{e}__f3_s{s}.npz")["gen"], chr(65 + i)))
        txt = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(txt).multiline_text((4, 2), textwrap.fill(EXP[e], 260), fill=(0, 255, 255))
        blocks.append(np.concatenate(rows + [np.asarray(txt)], 0))
    for k in range(0, len(blocks), 2):
        Image.fromarray(np.concatenate(blocks[k:k + 2], 0)).save(out / f"sheet_{k // 2}.jpg", quality=82)
    json.dump(key, open(O / f"blind_key{tag}.json", "w"), indent=1)
    print("sheets", (len(blocks) + 1) // 2, {e: len(v) for e, v in key.items()})


if __name__ == "__main__":  # usage: r37_strips.py [ARM,ARM,... TAG]
    main(tuple(sys.argv[1].split(",")), sys.argv[2]) if len(sys.argv) > 2 else main()
