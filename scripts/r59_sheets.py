"""Round 59 blind sheets: per round-51 edit (rounds 49, 50, 50b; 27 edits), the 3 existing 50-step L clips
(runs/<r>/h3_L/<it>__f3_s<s>.npz) and the 3 new 8-step distilled clips (runs/r59/<r>/h3_L8/<it>__f3_s<s>.npz) shuffled
together (rng 5959, fixed order of rounds and items). Rows: src, ed (the input H3 was given), then 1-6. Frames 11, 28,
45, 62, 79, 95 at 320x180. -> runs/r59/blind/<r>_<it>.jpg, key runs/r59/blind/key.json, expected outcomes (the items'
O texts, to label against) runs/r59/blind/expect.txt. Usage (cosmos25 + cv headless): python r59_sheets.py"""
import json
import random
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r59"
ROUNDS = ["r49", "r50", "r50b"]
FR = [11, 28, 45, 62, 79, 95]
TW, TH = 320, 180


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def row(v):
    return np.concatenate([np.asarray(Image.fromarray(v[min(i, len(v) - 1)]).resize((TW, TH), Image.BICUBIC)) for i in FR], 1)


def main():
    d = O / "blind"
    d.mkdir(parents=True, exist_ok=True)
    rng = random.Random(5959)
    key, exp = {}, []
    for r in ROUNDS:
        items = json.load(open(R / "runs" / r / "items.json"))
        for it in sorted(items):
            ks = [f"L50_s{s}" for s in (42, 2, 3)] + [f"L8_s{s}" for s in (42, 2, 3)]
            rng.shuffle(ks)
            inp = R / "runs" / r / "inputs_L" / it
            rows = [("src", read(inp / "src.mp4")), ("ed", read(inp / "none.mp4"))]
            for i, k in enumerate(ks):
                a, s = k.split("_s")
                f = (R / "runs" / r / "h3_L" if a == "L50" else O / r / "h3_L8") / f"{it}__f3_s{s}.npz"
                rows.append((str(i + 1), np.load(f)["gen"]))
                key[f"{r}|{it}|{i + 1}"] = k
            img = Image.fromarray(np.concatenate([row(v) for _, v in rows], 0))
            dr = ImageDraw.Draw(img)
            for j, (lab, _) in enumerate(rows):
                dr.rectangle([0, j * TH, 30, j * TH + 16], fill=(0, 0, 0))
                dr.text((3, j * TH + 2), lab, fill=(255, 255, 0))
            img.save(d / f"{r}_{it}.jpg", quality=88)
            exp.append(f"{r} {it} [{items[it]['kind']}/{items[it]['side']}] {items[it]['words']} -> {items[it]['O']}")
            print(r, it, flush=True)
    json.dump(key, open(d / "key.json", "w"), indent=1)
    (d / "expect.txt").write_text("\n".join(exp) + "\n")


if __name__ == "__main__":
    main()
