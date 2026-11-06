"""Round 31 part B strips: per item rows = real/input, r28 neutral f3 s42/s2, B1 arrow input + s42/s2, B2 onset input +
s42/s2, B3 no-gripper input + s42/s2 (only the arms that exist for the item). Frames 0 8 11 16 22 30 40 54 72 95.
B2 windows start later (strikes +8/+6, cups +5 frames at 24 fps), so B2 rows are on their own clock.
Out runs/r31/strips/<item>.jpg"""
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r31"
KS = (0, 8, 11, 16, 22, 30, 40, 54, 72, 95)
SW, SH = 288, 162
ITEMS = ["A_ball_train", "A_ball_block_fall", "A_duck_box_fall", "A_stack_release", "A_duck_hit", "B_cup_duck", "B_cup_train"]


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def row(v, lab):
    r = np.concatenate([np.asarray(Image.fromarray(v[min(k, len(v) - 1)]).resize((SW, SH))) for k in KS], 1)
    im = Image.fromarray(r)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 7 * len(lab) + 8, 13], fill=(0, 0, 0))
    d.text((3, 1), lab, fill=(255, 255, 0))
    return np.asarray(im)


def main():
    (O / "strips").mkdir(exist_ok=True)
    for p in ITEMS:
        ref = read(R / "runs/r28/inputs" / p / ("src.mp4" if p.startswith("A_") else "none.mp4"))
        rows = [row(ref, f"{p} real/input")]
        for s in (42, 2):
            rows.append(row(np.load(R / "runs/r28/h3" / f"{p}__f3_s{s}.npz")["gen"], f"r28 neutral s{s}"))
        for arm in ("b1", "b2", "b3"):
            d = O / f"inputs_{arm}" / p
            if not d.exists():
                continue
            rows.append(row(read(d / ("src.mp4" if arm == "b2" and p.startswith("A_") else "none.mp4")), f"{arm.upper()} input (pins 0-11)"))
            for s in (42, 2):
                f = O / f"h3_{arm}" / f"{p}__f3_s{s}.npz"
                if f.exists():
                    rows.append(row(np.load(f)["gen"], f"{arm.upper()} s{s}"))
        Image.fromarray(np.concatenate(rows, 0)).save(O / "strips" / f"{p}.jpg", quality=80)
        print(p, len(rows), flush=True)


if __name__ == "__main__":
    main()
