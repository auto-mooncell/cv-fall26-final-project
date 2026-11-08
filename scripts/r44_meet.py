"""Round 44 check: zoomed crops of the insert input (edit pasted over the original continuation) around the box at the
frames where the original moving object comes closest -> runs/r44/meet_<it>.jpg (depth: in front of / behind / into)."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project"); O = R / "runs/r44"
sys.path.insert(0, str(R / "scripts"))
import r44_run as R44  # noqa: E402
FR = {"P3": [12, 13, 14, 15, 16, 18, 22, 30], "M1": [55, 58, 61, 64, 67, 70, 74, 80],
      "M2": [20, 30, 40, 50, 60, 70, 80, 95], "I2": [11, 12, 13, 14, 15, 16, 18, 22]}
for it, ks in FR.items():
    x0, y0, x1, y1 = R44.ITEMS[it][1]
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    W = max(w, h) * 2.4
    X0, Y0 = int(max(0, min(960 - W, cx - W / 2))), int(max(0, min(544 - W * 0.6, cy - W * 0.3)))
    X1, Y1 = int(X0 + W), int(Y0 + W * 0.6)
    v = np.load(O / "edit" / it / "none.npy")
    tiles = []
    for k in ks:
        t = Image.fromarray(v[k][Y0:Y1, X0:X1]).resize((480, 288), Image.LANCZOS)
        ImageDraw.Draw(t).text((4, 4), f"{it} f{k}", fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    g = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:], 1)], 0)
    Image.fromarray(g).save(O / f"meet_{it}.jpg", quality=88)
    print(it, (X0, Y0, X1, Y1))
