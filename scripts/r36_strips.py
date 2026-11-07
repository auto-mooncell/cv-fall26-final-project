"""Round 36 part 2: blind labelling sheets. Per item: row 0 = real (src.mp4), then the 6 H3 seeds in a shuffled order
labelled A-F (key in runs/r36/blind_key.json, not to be opened before labels are written). Frames 0 11 20 32 48 64 80 95.
Also prints the prompt. -> runs/r36/blind/<item>.jpg (2 items per sheet -> blind/sheet_<k>.jpg)."""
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
SEEDS = (42, 2, 3, 4, 5, 6)


def row(v, lab):
    im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[min(k, len(v) - 1)]).resize((W, H))) for k in KS], 1))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
    d.text((3, 2), lab, fill=(255, 255, 0))
    return np.asarray(im)


def main():
    out = R / "runs/r36/blind"
    out.mkdir(parents=True, exist_ok=True)
    key, blocks = {}, []
    rng = random.Random(36)
    for d in sorted((R / "runs/r36/inputs").iterdir()):
        n = d.name
        with av.open(str(d / "src.mp4")) as c:
            real = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        seeds = [s for s in SEEDS if (R / "runs/r36/h3" / f"{n}__f3_s{s}.npz").exists()]
        order = seeds[:]
        rng.shuffle(order)
        key[n] = {chr(65 + i): s for i, s in enumerate(order)}
        rows = [row(real, f"{n[2:]} REAL")]
        for i, s in enumerate(order):
            rows.append(row(np.load(R / "runs/r36/h3" / f"{n}__f3_s{s}.npz")["gen"], chr(65 + i)))
        txt = Image.new("RGB", (rows[0].shape[1], 44), (20, 20, 20))
        ImageDraw.Draw(txt).multiline_text((4, 2), textwrap.fill("PROMPT: " + (d / "prompt.txt").read_text().strip(), 260),
                                           fill=(0, 255, 255))
        blocks.append(np.concatenate(rows + [np.asarray(txt)], 0))
    for k in range(0, len(blocks), 2):
        Image.fromarray(np.concatenate(blocks[k:k + 2], 0)).save(out / f"sheet_{k // 2}.jpg", quality=82)
    json.dump(key, open(R / "runs/r36/blind_key.json", "w"), indent=1)
    print("sheets", (len(blocks) + 1) // 2, {n: len(v) for n, v in key.items()})


if __name__ == "__main__":
    main()
