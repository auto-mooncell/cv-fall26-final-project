"""Round 45 placement aid (no GPU): for every round-44 source window, the original moving object's footprint per frame
(difference from the clip's median background; boxes of the changed pixels at frames 11, 20, 30, ... 95 with the frame
number) over frame 11 with the round-38 coordinate grid -> runs/r45/paths_<k>.jpg (2 clips per sheet) and
runs/r45/paths.json (per clip, per frame: bbox of the changed pixels).
Usage (venv cosmos25): python -I r45_paths.py"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
O = R / "runs/r45"
sys.path.insert(0, str(R / "scripts"))
import r38_prep as P38  # noqa: E402  (grid)

CLIPS = ["P1", "P2", "P3", "P4", "M1", "M2", "M3", "I1", "I2", "I4"]
KS = [11, 20, 30, 40, 50, 60, 70, 80, 95]


def main():
    O.mkdir(parents=True, exist_ok=True)
    out, tiles = {}, []
    for c in CLIPS:
        v = np.load(R / "runs/r44/edit" / c / "src.npy")
        bg = np.median(v[::3].astype(np.float32), 0)
        g = P38.grid(v[11], c)
        im = Image.fromarray(g) if g.shape[:2] == v[11].shape[:2] else Image.fromarray(v[11])
        base = np.asarray(im).astype(np.float32)
        dr_boxes = []
        out[c] = {}
        for k in range(11, 96):
            d = np.abs(v[k].astype(np.float32) - bg).mean(2)
            m = np.asarray(Image.fromarray((d > 30).astype(np.uint8) * 255).filter(ImageFilter.MinFilter(5))) > 0
            t = (k - 11) / 84
            base[m] = 0.6 * base[m] + 0.4 * np.array([255 * (1 - t), 60, 255 * t])
            if k in KS and m.sum() > 30:
                ys, xs = np.nonzero(m)
                b = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
                out[c][k] = b
                dr_boxes.append((k, b))
        im = Image.fromarray(base.clip(0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        for k, b in dr_boxes:
            dr.rectangle(b, outline=(255, 255, 0), width=1)
            dr.text((b[0] + 2, b[3] - 12), str(k), fill=(255, 255, 0))
        dr.text((6, 524), f"{c}: path red(11)->blue(95), yellow = bbox of changed pixels at frame k", fill=(255, 255, 0))
        tiles.append(np.asarray(im.resize((960, 544))))
    for k in range(0, len(tiles), 2):
        Image.fromarray(np.concatenate(tiles[k:k + 2], 0)).save(O / f"paths_{k // 2}.jpg", quality=85)
    json.dump(out, open(O / "paths.json", "w"), indent=1)
    print("paths done")


if __name__ == "__main__":
    main()
