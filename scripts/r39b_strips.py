"""Round 39b blind sheets: per item the edited input row, then 4 clips shuffled A-D: PF s42, PF s2 (end-to-end automatic),
O s42 and S s42 (from rounds 37b / 39a, mixed in so the arm is hidden). Key: runs/r38/blind_key_39b.json.
-> runs/r38/blind_39b/sheet_<k>.jpg (2 items per sheet)"""
import json
import random
import textwrap
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
KS = (0, 11, 20, 32, 48, 64, 80, 95)
W, H = 240, 135
EXP = {
    "E1": "domino in the gap. expected: the whole row falls, including the four on the left",
    "E2": "pillow under the mug. expected: mug lands on the pillow, does not break",
    "E3": "box at the table end (AMBIGUOUS). expected: ball hits the box, stops/bounces back, does not roll off",
    "E4": "sand removed. expected: ball hits the bare table and bounces",
    "E5": "ramp + blue block removed. expected: ball rolls on to the right and out of view",
    "E6": "red left leg removed. expected: on release, blue top tips left, pink falls with it",
    "E7": "green box removed. expected: ball rolls on to the right and out of view",
    "E8": "block in the grey ball's lane (AMBIGUOUS). expected: grey ball hits block, stops/bounces back",
    "N1": "kettlebell in the yellow ball's path. expected: yellow ball bounces back / stops, kettlebell stays",
    "N2": "duck removed. expected: nothing happens",
    "N4": "bowl of water removed. expected: paper lands on the bare table and stays",
    "N5": "water removed. expected: potato drops to the bottom of the empty glass, no splash",
    "N6": "kettlebell removed. expected: ball rolls on into the duck, pushes it or knocks it over",
    "N7": "kettlebell -> paper cup (AMBIGUOUS). expected: ball knocks the cup over/away",
    "N8": "sand -> pillow. expected: ball lands on the pillow, no high bounce",
    "N9": "yellow right leg removed. expected: on release, blue top tips right and falls, pink falls with it",
}


def row(v, lab):
    im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[min(k, len(v) - 1)]).resize((W, H))) for k in KS], 1))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
    d.text((3, 2), lab, fill=(255, 255, 0))
    return np.asarray(im)


def main():
    out = R / "runs/r38/blind_39b"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(392)
    key, blocks = {}, []
    for n in EXP:
        base = R / ("runs/r37" if n[0] == "E" else "runs/r38")
        ed = (R / "runs/r37/edit" / n / "none.mp4") if n[0] == "E" else (R / "runs/r38/edit" / n / "none.mp4")
        with av.open(str(ed)) as c:
            inp = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        clips = [("PF", R / "runs/r38/h3_PF", 42), ("PF", R / "runs/r38/h3_PF", 2), ("O", base / "h3_O", 42),
                 ("S", base / "h3_S", 42)]
        rng.shuffle(clips)
        key[n] = {chr(65 + i): f"{a}_s{s}" for i, (a, _, s) in enumerate(clips)}
        rows = [row(inp, f"{n} INPUT")]
        for i, (a, d, s) in enumerate(clips):
            rows.append(row(np.load(d / f"{n}__f3_s{s}.npz")["gen"], chr(65 + i)))
        txt = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(txt).multiline_text((4, 2), textwrap.fill("edit: " + EXP[n], 260), fill=(0, 255, 255))
        blocks.append(np.concatenate(rows + [np.asarray(txt)], 0))
    for k in range(0, len(blocks), 2):
        Image.fromarray(np.concatenate(blocks[k:k + 2], 0)).save(out / f"sheet_{k // 2}.jpg", quality=82)
    json.dump(key, open(R / "runs/r38/blind_key_39b.json", "w"), indent=1)
    print("sheets", (len(blocks) + 1) // 2)


if __name__ == "__main__":
    main()
