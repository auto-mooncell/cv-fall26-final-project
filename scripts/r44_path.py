"""Round 44 check (some inserts do not touch the original trajectory): per insert item, the original
moving object's path over frames 11..95 (pixels differing from the clip's median background, coloured by time) over the
edited frame 11 with the insert box -> runs/r44/path_<it>.jpg + path_all.jpg; prints the overlap of path and box.
Usage (venv cosmos25): python -I r44_path.py"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
O = R / "runs/r44"
sys.path.insert(0, str(R / "scripts"))
import r44_run as R44  # noqa: E402

INS = [k for k, v in R44.ITEMS.items() if v[0] == "insert" and k not in R44.DROP]


def main():
    rows = []
    for it in INS:
        box = R44.ITEMS[it][1]
        v = np.load(O / "edit" / it / "src.npy")
        ed = np.load(O / "edit" / it / "none.npy")[11]
        bg = np.median(v[::3].astype(np.float32), 0)
        tint = ed.astype(np.float32) * 0.6
        hit, first = 0, None
        for k in range(11, 96):
            d = np.abs(v[k].astype(np.float32) - bg).mean(2)
            m = np.asarray(Image.fromarray((d > 30).astype(np.uint8) * 255).filter(ImageFilter.MinFilter(3))) > 0
            t = (k - 11) / 84
            col = np.array([255 * (1 - t), 80, 255 * t], np.float32)
            tint[m] = 0.5 * tint[m] + 0.5 * col
            x0, y0, x1, y1 = box
            n = int(m[y0:y1, x0:x1].sum())
            if n > 50:
                hit += 1
                first = first if first is not None else k
        im = Image.fromarray(tint.clip(0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        dr.rectangle(box, outline=(255, 255, 0), width=3)
        dr.text((6, 6), f"{it}: original path (red=frame11 -> blue=95), box yellow; frames with path in box: {hit} first {first}",
                fill=(255, 255, 0))
        im.save(O / f"path_{it}.jpg", quality=88)
        rows.append(np.asarray(im.resize((720, 408))))
        print(it, "box", box, "frames_in_box", hit, "first", first, flush=True)
    Image.fromarray(np.concatenate(rows, 0)).save(O / "path_all.jpg", quality=85)
    print("path done")


if __name__ == "__main__":
    main()
