"""Round 30 predictor check on set P: per clip one row of real frames 0 11 22 40 60 95 plus a text panel with the scene
line and the VLM prediction. 8 clips per sheet -> runs/r30/pstrips/p<k>.jpg."""
import json
import textwrap
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r30"
KS = (0, 11, 22, 40, 60, 95)
SW, SH, TW = 320, 180, 560


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def main():
    pred = json.load(open(O / "pred.json"))
    items = sorted(p.name for p in (O / "inputs_p").iterdir())
    (O / "pstrips").mkdir(exist_ok=True)
    rows = []
    for i, p in enumerate(items):
        v = read(O / "inputs_p" / p / "src.mp4")
        cells = [np.asarray(Image.fromarray(v[min(k, len(v) - 1)]).resize((SW, SH))) for k in KS]
        panel = Image.new("RGB", (TW, SH), (20, 20, 20))
        d = ImageDraw.Draw(panel)
        txt = f"{i}: {p}\nPRED: " + pred.get(p, "-")
        d.multiline_text((4, 2), "\n".join(textwrap.fill(t, 88) for t in txt.split("\n")), fill=(255, 255, 0))
        rows.append(np.concatenate(cells + [np.asarray(panel)], 1))
    for k in range(0, len(rows), 8):
        Image.fromarray(np.concatenate(rows[k:k + 8], 0)).save(O / "pstrips" / f"p{k // 8}.jpg", quality=82)
    print(len(rows), len(v))


if __name__ == "__main__":
    main()
