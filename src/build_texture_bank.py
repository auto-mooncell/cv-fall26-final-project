"""Texture bank of real-image crops for appearance anchoring (v3). Sources: CO3D frames and TAP-Vid DAVIS
frames (training-only footage, never PCVE). Each crop is 256x256 PNG, random scale/position, light jitter."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np

CO3D = Path("/path/to/datasets/atlas_real/co3d_small_extracted")
DAVIS = Path("/path/to/datasets/atlas_real/tapvid/tapvid_davis/tapvid_davis.pkl")


def crop(img, rng, n=256):
    h, w = img.shape[:2]
    s = int(rng.uniform(0.15, 0.6) * min(h, w))
    y, x = int(rng.integers(0, h - s + 1)), int(rng.integers(0, w - s + 1))
    return cv2.resize(img[y:y + s, x:x + s], (n, n), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    imgs = [p for seq in sorted(CO3D.glob("*/*")) for p in sorted((seq / "images").glob("*.jpg"))[::25]]
    frames = []
    if DAVIS.exists():
        with open(DAVIS, "rb") as f:
            for item in pickle.load(f).values():
                v = np.asarray(item["video"])
                frames += [np.ascontiguousarray(v[i][..., ::-1]) for i in range(0, len(v), 20)]
    k = 0
    while k < a.n:
        img = cv2.imread(str(imgs[rng.integers(len(imgs))])) if rng.random() < 0.6 or not frames else frames[rng.integers(len(frames))]
        c = crop(img, rng)
        if c.std() < 6:  # skip flat crops
            continue
        cv2.imwrite(str(a.out / f"tex_{k:04d}.png"), c); k += 1
    print(f"{k} textures -> {a.out} (co3d images {len(imgs)}, davis frames {len(frames)})")


if __name__ == "__main__":
    main()
