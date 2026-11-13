"""Round 69 set R (no GPU): review sheets of the items (written before any edit). Per item one row: window frame 11 with
the edit box in red, then the original frames khit-4, khit+8 and 95, with the item id, side, object and the start of the
expected outcome O. 8 items per image -> runs/r69/rm/review_<k>.jpg. Usage (venv cosmos25): python r69_rm_review.py [ITEM_ID ...]"""
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r69/rm"
W0, H0 = 400, 227
W1, H1 = 300, 170


def read(p):
    with av.open(str(p)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def main():
    items = json.load(open(O / "items.json"))
    only = sys.argv[1:]  # optional item ids -> a check sheet in runs/r69/rm/survey instead of the review sheets
    if only:
        items = {k: v for k, v in items.items() if k in only}
    cache, rows = {}, []
    for iid, it in items.items():
        if it["src"] not in cache:
            cache = {it["src"]: read(R / it["src"] / "src.mp4")}  # keep one window in memory
        v = cache[it["src"]]
        f11 = Image.fromarray(v[11])
        ImageDraw.Draw(f11).rectangle(it["box"], outline=(255, 0, 0), width=4)
        f11 = f11.resize((W0, H0), Image.BILINEAR)
        kh = it["khit"]
        ks = [max(12, kh - 4), min(95, kh + 8), 95]
        tiles = [np.asarray(f11)]
        for k in ks:
            t = Image.fromarray(v[k]).resize((W1, H1), Image.BILINEAR)
            ImageDraw.Draw(t).text((3, H1 - 12), f"k{k}", fill=(255, 255, 0))
            tiles.append(np.pad(np.asarray(t), ((0, H0 - H1), (0, 0), (0, 0))))
        row = Image.new("RGB", (W0 + 3 * W1, H0 + 34), (0, 0, 0))
        row.paste(Image.fromarray(np.concatenate(tiles, 1)), (0, 0))
        dr = ImageDraw.Draw(row)
        dr.text((W0 + 4, H1 + 4), f"{iid}  [{it['side']}]  khit={kh}  obj: {it['obj']}", fill=(0, 255, 255))
        dr.text((W0 + 4, H1 + 20), f"mover: {it['mover']}", fill=(200, 200, 200))
        o = it["O"]
        dr.text((4, H0 + 3), "O: " + o[:150], fill=(255, 255, 255))
        dr.text((4, H0 + 18), "   " + o[150:300], fill=(255, 255, 255))
        rows.append(np.asarray(row))
    for k in range(0, len(rows), 8):
        rs = rows[k:k + 8]
        rs = [np.pad(r, ((0, 4), (0, 0), (0, 0)), constant_values=255) for r in rs]
        name = f"survey/check_{k // 8}.jpg" if only else f"review_{k // 8}.jpg"
        Image.fromarray(np.concatenate(rs, 0)).save(O / name, quality=85)
    print("review sheets", (len(rows) + 7) // 8, "items", len(rows))


if __name__ == "__main__":
    main()
