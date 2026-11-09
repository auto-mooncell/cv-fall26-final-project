"""Round 46 survey (no GPU): contact sheets of Physics-IQ center-view clips where an object moves along a table / floor
(candidates for clear-depth insert scenes). One row per clip = 8 frames (60, 89, 110, 130, 150, 170, 200, 239) at 240 px
-> runs/r46/sheet_piq_<k>.jpg. Usage (venv cosmos25): python -I r46_sheet.py"""
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r46"
D = R / "data/piq_full/videos"
NAMES = ["ball-hits-nothing", "ball-rolls-off", "ball-rolls-on-glass", "roll-behind-box", "roll-front-box",
         "two-balls-pass", "ball-ramp", "rolling-reflection", "ball-train", "balls-collide", "ball-hits-duck",
         "roll-in-box", "smiley-ball-rotates", "solid-ball-peakaboo", "marble-run-x", "marble-run-y",
         "duck-and-dominos", "block-domino"]
KS = (60, 89, 110, 130, 150, 170, 200, 239)


def main():
    O.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in NAMES:
        p = next(iter(D.glob(f"*trimmed-{n}.mp4")), None)
        if p is None:
            print("missing", n)
            continue
        with av.open(str(p)) as c:
            fr = [f.to_image() for f in c.decode(video=0)]
        w, h = fr[0].size
        tiles = [np.asarray(fr[min(k, len(fr) - 1)].resize((240, int(240 * h / w)))) for k in KS]
        row = Image.fromarray(np.concatenate(tiles, 1))
        ImageDraw.Draw(row).text((4, 4), f"{n} {w}x{h} {len(fr)}f", fill=(255, 255, 0))
        rows.append(np.asarray(row))
        print(n, w, h, len(fr), flush=True)
    for k in range(0, len(rows), 6):
        Image.fromarray(np.concatenate(rows[k:k + 6], 0)).save(O / f"sheet_piq_{k // 6}.jpg", quality=85)
    print("sheet done")


if __name__ == "__main__":
    main()
