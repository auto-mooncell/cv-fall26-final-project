"""Round 29 strips: per item rows = real/input, round-28 f3 s42, s2, then the arm's runs; frames 11 16 22 30 40 54 72 95."""
import sys
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project")
KS = (11, 16, 22, 30, 40, 54, 72, 95)
SW, SH = 320, 180
ITEMS = ["A_ball_train", "A_ball_block_fall", "A_duck_box_fall", "A_stack_release", "A_duck_hit", "B_cup_duck", "B_cup_train"]
ARMS = {"K": ("runs/r29/h3_kf", "kf", (42, 2)), "O": ("runs/r29/h3_out", "f3", (42, 2)), "S": ("runs/r29/h3_seed", "f3", (3, 4, 5, 6))}


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def row(v, lab):
    r = np.concatenate([np.asarray(Image.fromarray(v[min(k, len(v) - 1)]).resize((SW, SH))) for k in KS], 1)
    im = Image.fromarray(r); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 7 * len(lab) + 8, 13], fill=(0, 0, 0)); d.text((3, 1), lab, fill=(255, 255, 0))
    return np.asarray(im)


for p in ITEMS:
    ref = read(R / "runs/r28/inputs" / p / ("src.mp4" if p.startswith("A_") else "none.mp4"))
    rows = [row(ref, f"{p} real/input")]
    for s in (42, 2):
        rows.append(row(np.load(R / "runs/r28/h3" / f"{p}__f3_s{s}.npz")["gen"], f"r28 f3 s{s}"))
    for arm, (d, tag, seeds) in ARMS.items():
        for s in seeds:
            f = R / d / f"{p}__{tag}_s{s}.npz"
            rows.append(row(np.load(f)["gen"] if f.exists() else np.full_like(ref, 60), f"{arm} s{s}" + ("" if f.exists() else " missing")))
    (R / "runs/r29/strips").mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, 0)).save(R / "runs/r29/strips" / f"{p}.jpg", quality=80)
    print(p, flush=True)
