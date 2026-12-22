"""Round 51 shared helpers: the 27 edits of rounds 49 / 50a / 50b as one list, their inputs, and the output convention.
Item id = "<round>_<item>" (round in r49, r50, r50b). Outputs of every baseline: runs/r51/<method>/<id>__s<seed>.npz with
gen = 96 frames on the 24 fps window clock, 360x640 uint8 (the H3 convention), written atomically, split between copies by
claim files (r29_cosmos.claim)."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

R = Path(os.environ["PROJECT_ROOT"])
O = R / "runs/r51"
ROUNDS = {"r49": R / "runs/r49", "r50": R / "runs/r50", "r50b": R / "runs/r50b"}
for _r in os.environ.get("R51_EXTRA", "").split():   # round 53: extra rounds' removals through the same runners
    ROUNDS[_r] = R / "runs" / _r
SEEDS = (42, 2, 3)


def items():
    out = {}
    for rnd, d in ROUNDS.items():
        for it, v in json.load(open(d / "items.json")).items():
            out[f"{rnd}_{it}"] = dict(v, round=rnd, item=it, rdir=str(d))
    return out


def read(p, size=None):
    import av
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24", **({"width": size[0], "height": size[1]} if size else {}))
                         for f in c.decode(video=0)])


def src(v):
    return read(R / v["src"] / "src.mp4")


def none(v):
    return np.load(Path(v["rdir"]) / "edit" / v["item"] / "none.npy")


def edit_masks(v, dil=15):
    """per-frame edit region (96, 544, 960) bool: where the edited input differs from the original, dilated"""
    import cv2
    s, n = src(v).astype(np.int16), none(v).astype(np.int16)
    k = np.ones((2 * dil + 1, 2 * dil + 1), np.uint8)
    m = (np.abs(s - n).max(-1) > 12).astype(np.uint8)
    return np.stack([cv2.dilate(cv2.morphologyEx(f, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), k) > 0 for f in m])


def unpack(m, w=640, h=360):
    return np.unpackbits(m, axis=1)[:, :w * h].reshape(len(m), h, w).astype(bool)


def removal_masks(i, v, dil=15):
    """removals: the edit region OR the removed object's SAM 2.1 track in the original (tracks/orig), dilated, so the
    object is masked wherever it goes (a static-region mask lets it reappear once it moves). None if no track yet."""
    import cv2
    p = O / "tracks" / "orig" / f"{i}__s0.npz"
    if not p.exists():
        return None
    t = np.load(p)
    tr = unpack(t["removed__mask"])
    k = np.ones((2 * dil + 1, 2 * dil + 1), np.uint8)
    tr = np.stack([cv2.dilate(cv2.resize(f.astype(np.uint8), (960, 544), interpolation=cv2.INTER_NEAREST), k) > 0
                   for f in tr])
    return edit_masks(v, dil) | tr


def instruction(v):
    w = v["words"].strip().rstrip(".")
    for a, b in (("added ", "Add "), ("removed ", "Remove ")):
        if w.startswith(a):
            return b + w[len(a):] + "."
    return w[0].upper() + w[1:] + "."


def ref_crop(v, pad=12):
    """inserts: the added object cut from the edited frame 11 (reference image for Kiwi / VACE); None for removals"""
    if v["kind"] != "insert":
        return None
    m = edit_masks(v, dil=0)[11]
    ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(960, xs.max() + pad), min(544, ys.max() + pad)
    return Image.fromarray(none(v)[11][y0:y1, x0:x1])


def claim(dst):
    c = str(dst) + ".claim"
    try:
        if time.time() - os.path.getmtime(c) > 3600:
            os.remove(c)
    except OSError:
        pass
    try:
        os.close(os.open(c, os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def save(dst, frames, n_native):
    """frames: native output (T, H, W, 3) uint8 covering the 4 s window -> 96 frames, 360x640"""
    T = len(frames)
    idx = np.clip(np.round(np.arange(96) * (T - 1) / 95).astype(int), 0, T - 1)
    g = np.stack([np.asarray(Image.fromarray(frames[i]).resize((640, 360), Image.BILINEAR)) for i in idx])
    tmp = str(dst)[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, gen=g, native_frames=n_native)
    os.rename(tmp, dst)


def todo(method):
    its = items()
    prof = os.environ.get("R51_PROFILE_IDS")
    if prof:                                   # profiling pass: listed ids, seed 42, separate output dir
        d = O / "profile" / method
        d.mkdir(parents=True, exist_ok=True)
        return d, [(i, 42) for i in prof.split() if not (d / f"{i}__s42.npz").exists()], its
    d = O / method
    d.mkdir(parents=True, exist_ok=True)
    return d, [(i, s) for s in SEEDS for i in its if not (d / f"{i}__s{s}.npz").exists()], its
