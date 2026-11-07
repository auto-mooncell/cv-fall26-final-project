"""Round 39a (copy of r37_strips.py for runs/r38, N items, arms O,S): blind labelling sheets. Per item: row 0 = the edited input (none.mp4, pinned frames are real), then the 4 H3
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
O = R / "runs/r38"
KS = (0, 11, 20, 32, 48, 64, 80, 95)
W, H = 240, 135
EXP = {
    "N1": "edit: kettlebell in the yellow ball's path. expected: yellow ball bounces back / stops, kettlebell stays, blue ball keeps rolling left",
    "N2": "edit: duck removed. expected: nothing happens",
    "N4": "edit: bowl of water removed. expected: paper lands on the bare table and stays, no splash",
    "N5": "edit: water removed. expected: potato drops to the bottom of the empty glass and stops, no splash",
    "N6": "edit: kettlebell removed. expected: ball rolls on into the duck, pushes it or knocks it over",
    "N7": "edit: kettlebell -> paper cup (AMBIGUOUS). expected: ball knocks the cup over/away, may go on to the duck",
    "N8": "edit: sand -> pillow. expected: ball lands on the pillow, sinks in a little, no high bounce",
    "N9": "edit: yellow right leg removed. expected: on release, blue top tips right and falls, pink falls with it",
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
