"""Round 30 strips (7 round-29 failures): rows = real/input, r29 O (hand-written outcome) s42/s2, V (VLM outcome) s42/s2,
L (V + predicted end keyframe) s42/s2, Lo (O + real end keyframe) s42/s2. Frames 11 16 22 30 40 54 72 95; a 9th column
shows the end keyframe given to L / Lo. Output runs/r30/strips/<item>.jpg."""
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r30"
KS = (11, 16, 22, 30, 40, 54, 72, 95)
SW, SH = 320, 180
ITEMS = ["A_ball_train", "A_ball_block_fall", "A_duck_box_fall", "A_stack_release", "A_duck_hit", "B_cup_duck", "B_cup_train"]
ARMS = [("O", R / "runs/r29/h3_out", "f3", None), ("V", O / "h3_v7", "f3", None),
        ("L", O / "h3_L", "L", O / "end_pred"), ("Lo", O / "h3_Lo", "Lo", O / "end_real")]


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def label(a, lab):
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 7 * len(lab) + 8, 13], fill=(0, 0, 0))
    d.text((3, 1), lab, fill=(255, 255, 0))
    return np.asarray(im)


def row(v, lab, end=None):
    cells = [np.asarray(Image.fromarray(v[min(k, len(v) - 1)]).resize((SW, SH))) for k in KS]
    cells.append(np.asarray(Image.open(end).convert("RGB").resize((SW, SH))) if end is not None and end.exists()
                 else np.zeros((SH, SW, 3), np.uint8))
    if end is not None:
        cells[-1] = label(cells[-1], "end keyframe")
    return label(np.concatenate(cells, 1), lab)


def main():
    (O / "strips").mkdir(exist_ok=True)
    for p in ITEMS:
        ref = read(R / "runs/r28/inputs" / p / ("src.mp4" if p.startswith("A_") else "none.mp4"))
        rows = [row(ref, f"{p} real/input")]
        for arm, d, tag, ends in ARMS:
            for s in (42, 2):
                f = d / f"{p}__{tag}_s{s}.npz"
                if not f.exists():
                    continue
                rows.append(row(np.load(f)["gen"], f"{arm} s{s}", ends / f"{p}.png" if ends else None))
        Image.fromarray(np.concatenate(rows, 0)).save(O / "strips" / f"{p}.jpg", quality=80)
        print(p, len(rows), flush=True)


if __name__ == "__main__":
    main()
