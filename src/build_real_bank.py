"""Real-appearance bank for v6 (`gen_insert_pairs.py --realistic`). Source: CO3D frames with object masks
(training-only footage, never PCVE or real_eval; CO3D licence CC BY-NC 4.0, research use).

  backdrops/  floor / table photos: the region of a frame below the masked object, which in CO3D's
              downward-looking captures is the surface the object stands on; cropped to the 480:272 render
              aspect and stored at 960x544.
  round/      256x256 crops from inside the mask of round objects (ball, apple, donut, cake, orange), for balls.
  boxy/       256x256 crops from inside the mask of box-like objects (book, laptop, keyboard, cellphone, handbag,
              backpack, bench, toaster, microwave, suitcase), for boxes, planks and strokes.
  white.png   plain texture for the simulator floor (its shading multiplies the backdrop).
Sequences are split by name hash so that no sequence gives both a backdrop and an object texture.
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import cv2
import numpy as np

CO3D = Path("/path/to/datasets/atlas_real/co3d_small_extracted")
ROUND = {"ball", "apple", "donut", "cake", "orange"}
BOXY = {"book", "laptop", "keyboard", "cellphone", "handbag", "backpack", "bench", "toaster", "microwave", "suitcase"}
AR = 480 / 272


def mask_box(m):
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None


def backdrop(img, m, rng):
    """Full-width strip below the object (the supporting surface; above it there are often walls or the horizon),
    cropped to the render aspect."""
    h, w = img.shape[:2]
    b = mask_box(m)
    if b is None:
        return None
    x0, y0, x1, y1 = b
    pad = int(0.03 * h)
    best = (y1 + pad, h)
    sh = best[1] - best[0]
    if sh <= 0:
        return None
    cw = min(w, int(sh * AR))
    ch = int(cw / AR)
    if cw < 0.6 * w or ch < 250:  # too small to cover the frame without heavy upsampling
        return None
    top = best[0] + int(rng.integers(0, sh - ch + 1))
    left = int(rng.integers(0, w - cw + 1))
    crop = img[top:top + ch, left:left + cw]
    if m[top:top + ch, left:left + cw].mean() > 0.01:  # object pixels leaked in
        return None
    return cv2.resize(crop, (960, 544), interpolation=cv2.INTER_AREA)


def surface(img, m, rng, n=256):
    """Square crop from inside the object mask (shrunk bbox, mostly object pixels)."""
    b = mask_box(m)
    if b is None:
        return None
    x0, y0, x1, y1 = b
    s = int(min(x1 - x0, y1 - y0) * rng.uniform(0.45, 0.7))
    if s < 80:
        return None
    cx, cy = (x0 + x1) // 2 + int(rng.normal(0, 0.05 * s)), (y0 + y1) // 2 + int(rng.normal(0, 0.05 * s))
    xa, ya = max(cx - s // 2, 0), max(cy - s // 2, 0)
    crop, cm = img[ya:ya + s, xa:xa + s], m[ya:ya + s, xa:xa + s]
    if cm.size == 0 or cm.mean() < 0.9:
        return None
    return cv2.resize(crop, (n, n), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=12, help="use every k-th frame of a sequence")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for k in ("backdrops", "round", "boxy"):
        (a.out / k).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out / "white.png"), np.full((8, 8, 3), 255, np.uint8))
    counts = {"backdrops": 0, "round": 0, "boxy": 0}
    for seq in sorted(CO3D.glob("*/*")):
        cat = seq.parent.name
        use_obj = cat in ROUND | BOXY and zlib.crc32(seq.name.encode()) % 2 == 0
        for f in sorted((seq / "images").glob("*.jpg"))[::a.every]:
            mp = seq / "masks" / (f.stem + ".png")
            if not mp.exists():
                continue
            img, m = cv2.imread(str(f)), cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127
            if use_obj:
                kind = "round" if cat in ROUND else "boxy"
                out = surface(img, m, rng)
            else:
                kind, out = "backdrops", backdrop(img, m, rng)
            if out is not None:
                cv2.imwrite(str(a.out / kind / f"{cat}_{seq.name}_{f.stem}.{'jpg' if kind == 'backdrops' else 'png'}"), out)
                counts[kind] += 1
    print(counts)


if __name__ == "__main__":
    main()
