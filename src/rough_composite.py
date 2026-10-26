"""Round 17: rough composites of a counterfactual, the input of a learned refiner (warp-then-refine).

Given a Kubric pair with per-object instance masks (src_seg / tgt_seg: 0 background, k = object k, the last id the
inserted object), build what a compositor that knows the counterfactual motion would produce on a real clip:
  - frames before t_e: the source;
  - from t_e: every original object is removed from its source position (hole filled from a background plate) and
    pasted at its counterfactual position (target mask of that frame) with pixels translated from one source frame
    where it is most visible (no rotation, no relighting); the inserted object likewise from the editor's input at t_e.
Degradations (training only) imitate the real compositor's failures: a blurred / partly wrong plate, ghost residue at
the old position, masks eroded or dilated by a few pixels, an object missing for a few frames.
The refiner's mask covers what the compositor changed (old positions, pasted sprites; dilated); the target is the true
render. Only the counterfactual object positions are taken from the target (as a motion model would provide).
"""
from __future__ import annotations

import cv2
import numpy as np


def background_plate(source, src_seg):
    """Per-pixel median of the source over frames where no object covers it; never-uncovered pixels inpainted."""
    v = source.astype(np.float32)
    v[src_seg > 0] = np.nan
    plate = np.nanmedian(v, axis=0)
    hole = np.isnan(plate).any(-1)
    plate = np.nan_to_num(plate, nan=0).clip(0, 255).astype(np.uint8)
    if hole.any():
        plate = cv2.inpaint(plate, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    return plate


def _sprite(frames, seg, k, upto):
    """Pixels and mask of object k from the frame (<= upto) where it covers the most pixels."""
    areas = [(seg[t] == k).sum() for t in range(upto + 1)]
    r = int(np.argmax(areas))
    if areas[r] == 0:
        return None
    m = seg[r] == k
    ys, xs = np.nonzero(m)
    return frames[r], m, np.array([xs.mean(), ys.mean()])


def rough_composite(source, cond, src_seg, tgt_seg, t_e, rng=None, degrade=False, ring=False, grey_holes=False):
    """Returns (composite T x H x W x 3 uint8, refine mask T x H x W bool). ring=True (round 17 r2): the interior of
    every pasted sprite (eroded 2 px) is left out of the mask, so the object's real pixels are kept and only the
    holes and a ring around the sprites (edges, shadows, contact) are refined."""
    rng = rng or np.random.default_rng(0)
    T, H, W = source.shape[:3]
    ids = [int(k) for k in np.unique(np.concatenate([np.unique(src_seg), np.unique(tgt_seg)])) if k > 0]
    k_ins = max(ids) if ids else 0
    plate = background_plate(source, src_seg)
    if degrade and rng.random() < 0.5:
        plate = cv2.GaussianBlur(plate, (0, 0), float(rng.uniform(1.0, 3.0)))
    sprites = {}
    for k in ids:
        if k == k_ins:
            sprites[k] = _sprite(cond, np.where(tgt_seg[: t_e + 1] == k, k, 0), k, t_e)
        else:
            sprites[k] = _sprite(source, src_seg, k, T - 1)
    missing = {}
    if degrade:
        for k in ids:
            if rng.random() < 0.1:
                s = int(rng.integers(t_e, T))
                missing[k] = range(s, min(s + int(rng.integers(2, 10)), T))
    comp = source.copy()
    pasted = np.zeros(src_seg.shape, bool)
    for t in range(t_e, T):
        fr = comp[t]
        old = src_seg[t] > 0
        fr[old] = plate[old]
        if degrade and rng.random() < 0.3:  # ghost residue at the old positions
            a = float(rng.uniform(0.15, 0.4))
            fr[old] = (a * source[t][old] + (1 - a) * fr[old]).astype(np.uint8)
        # Only the counterfactual position (the centroid of the target mask) is used, as a motion model would give it;
        # the pasted shape is the object's own source sprite (a real compositor has no counterfactual silhouette).
        # Painter's order: objects lower in the image are drawn last (closer to the camera).
        placed = []
        for k in ids:
            sp = sprites.get(k)
            if sp is None or (k in missing and t in missing[k]):
                continue
            ys, xs = np.nonzero(tgt_seg[t] == k)
            if not len(xs):
                continue
            placed.append((ys.mean(), k, np.array([xs.mean(), ys.mean()])))
        for _, k, c1 in sorted(placed, key=lambda x: x[0]):
            img, sm, c0 = sprites[k]
            if degrade and rng.random() < 0.5:
                kernel = np.ones((3, 3), np.uint8)
                it = int(rng.integers(1, 3))
                sm = (cv2.dilate if rng.random() < 0.5 else cv2.erode)(sm.astype(np.uint8), kernel, iterations=it).astype(bool)
            dx, dy = (c1 - c0).round().astype(int)
            yy, xx = np.nonzero(sm)
            ty, tx = yy + dy, xx + dx
            ok = (ty >= 0) & (ty < H) & (tx >= 0) & (tx < W)
            fr[ty[ok], tx[ok]] = img[yy[ok], xx[ok]]
            pasted[t, ty[ok], tx[ok]] = True
    # what a compositor knows it changed: the old object positions and the pasted sprites (not the true silhouettes);
    # dilated generously so the refiner can fix shapes, shadows and contact
    changed = (src_seg > 0) | pasted
    changed[:t_e] = False
    mask = np.stack([cv2.dilate(c.astype(np.uint8), np.ones((11, 11), np.uint8)) for c in changed]).astype(bool)
    if ring:
        interior = np.stack([cv2.erode(p.astype(np.uint8), np.ones((5, 5), np.uint8)) for p in pasted]).astype(bool)
        mask &= ~interior
    if grey_holes:  # round 17 r3: the vacated positions are greyed, the refiner inpaints them from context
        holes = (src_seg > 0) & ~pasted
        holes[:t_e] = False
        holes = np.stack([cv2.dilate(h.astype(np.uint8), np.ones((5, 5), np.uint8)) for h in holes]).astype(bool) & mask
        comp[holes] = 127
    return comp, mask
