"""Static scene geometry for the image-plane physics (round 18): where a free object can roll, what stops it, where
it falls off.

The physics baseline (track_physics2d) only knew walls that a source object visibly bounced off, so counterfactual
balls rolled through boxes, ramps and back walls and floated past table edges. Here the clip's clean plate is
segmented with SAM2 (point prompts, no text):
  support   masks prompted at the ground points of the source objects (where they actually rolled: table, glass,
            ramp, the inside of a box they entered) -> passable;
  obstacle  other masks that touch the support and stand on it (centroid above their contact with the support, or
            enclosed by it, or enclosing it like billiard rails) -> a free object's ground point bounces off them;
  drop      masks touching the support from below / the side (table front face, floor beside the table) -> the
            object falls (image-plane gravity) once its ground point enters them.
Everything else is unknown (e.g. outside the frame) and passable. Ground point = centre + (0, 0.6 r).
`extract(plate, tracks)` -> label map (H, W) uint8 {0 unknown, 1 support, 2 obstacle, 3 drop}.
"""
from __future__ import annotations

import cv2
import numpy as np

SAM_CKPT = "/path/to/project/weights/sam2.1/sam2.1_hiera_large.pt"  # sam2 1.1.0 (cache/pcve_eval_site)
UNKNOWN, SUPPORT, OBSTACLE, DROP = 0, 1, 2, 3
# round 19: ground point offset in radii below the centre. 0.6 suits views from above; at table height (pool break
# close-up) 0.6 r lands on the far rail, so real_eval_v2 uses 1.15 (just below the outline)
GROUND = float(__import__("os").environ.get("CR_GROUND", "0.6"))
_PRED = None


def _sam():
    global _PRED
    if _PRED is None:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        _PRED = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", SAM_CKPT, device="cuda"))
    return _PRED


def _masks(img: np.ndarray, pts: np.ndarray, chunk: int = 64):
    """Single-point prompts -> (N, 3, H, W) bool masks and (N, 3) predicted IoU."""
    import torch
    pred = _sam()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred.set_image(img)
        ms, ss = [], []
        for i in range(0, len(pts), chunk):
            p = pts[i:i + chunk].astype(np.float32)[:, None, :]
            m, s, _ = pred.predict(point_coords=p, point_labels=np.ones((len(p), 1), np.int32), multimask_output=True)
            if m.ndim == 3:
                m, s = m[None], s[None]
            ms.append(m > 0.5 if m.dtype != bool else m)
            ss.append(np.asarray(s, np.float32))
    return np.concatenate(ms), np.concatenate(ss)


def _nms(masks: list, scores: list, thr: float = 0.7) -> list:
    keep = []
    for i in np.argsort(scores)[::-1]:
        m = masks[i]
        if all((m & k).sum() / max((m | k).sum(), 1) < thr for k in keep):
            keep.append(m)
    return keep


def _ground(tracks: list) -> list:
    """Per track: (N, 2) ground points (centre + (0, 0.6 r)) of the frames before the object first falls (falling:
    image-down acceleration > 0.06 r / frame^2 while moving mostly downwards; whatever follows a fall, e.g. rolling
    on the floor, is not the scene's support)."""
    out = []
    for uv, r in tracks:
        ok = ~np.isnan(uv[:, 0])
        if ok.sum() < 5:
            out.append(np.zeros((0, 2), np.float32))
            continue
        idx = np.arange(len(uv))
        f = np.stack([np.interp(idx, idx[ok], uv[ok, k]) for k in range(2)], 1)
        sm = np.stack([np.convolve(np.pad(f[:, k], 2, mode="edge"), np.ones(5) / 5, mode="valid") for k in range(2)], 1)
        v = np.gradient(sm, axis=0)
        ay = np.gradient(v[:, 1])
        fall = (ay > 0.06 * r) & (v[:, 1] > 0.5 * np.linalg.norm(v, axis=1)) & (idx > idx[ok][0])
        t_fall = int(np.argmax(fall)) if fall.any() else len(uv)
        keep = ok & (idx < t_fall)
        out.append((f[keep] + np.array([0, GROUND * r])).astype(np.float32))
    return out


def extract(plate: np.ndarray, tracks: list, exclude: np.ndarray | None = None, grid: tuple = (32, 18)):
    """tracks: [(uv (T, 2) with NaN where unseen, radius px)]; exclude: pixels of tracked objects (bodies of their own).
    Returns (label map, [secondary support masks])."""
    H, W = plate.shape[:2]
    A = H * W
    lab = np.zeros((H, W), np.uint8)
    inb = lambda p: p[(p[:, 0] >= 0) & (p[:, 0] < W - 1) & (p[:, 1] >= 0) & (p[:, 1] < H - 1)]
    gps = [inb(g) for g in _ground(tracks)]
    allp = np.concatenate(gps) if gps else np.zeros((0, 2), np.float32)
    if len(allp) == 0:
        return lab, []
    sel = allp[np.linspace(0, len(allp) - 1, min(len(allp), 96)).round().astype(int)]
    m, s = _masks(plate, sel)
    cands, csc = [], []  # per prompt: the smallest confident mask of at least 1% of the frame (cloth, not cloth + rails)
    for mm, ss in zip(m, s):
        ok = [k for k in range(3) if ss[k] > 0.5 and 0.01 * A <= mm[k].sum() < 0.9 * A]
        if ok:
            k = min(ok, key=lambda k: mm[k].sum())
            cands.append(mm[k])
            csc.append(float(ss[k]))
    if not cands:
        return lab, []
    cands = _nms(cands, csc, 0.85)
    inside = lambda mk, p: mk[p[:, 1].astype(int), p[:, 0].astype(int)]
    cells = np.unique((allp // 8).astype(int), axis=0) * 8 + 4  # distinct places: a resting object counts once
    main = max(cands, key=lambda mk: inside(mk, cells).sum())
    kept = [g for g in gps if len(g) and inside(main, g).mean() >= 0.5]  # tracks off the main support are spurious
    kp = np.concatenate(kept) if kept else allp
    sup = main.copy()
    comps = []
    for mk in cands:  # secondary supports reached by kept tracks (glass, ramp, a box they enter)
        touch = (cv2.dilate(main.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & mk).any()
        if touch and inside(mk, kp).sum() >= 3 and (mk & ~sup).sum() > 0.005 * A:
            comps.append(mk & ~sup)
            sup |= mk
    # other regions: grid prompts, best mask per point, de-duplicated
    gx, gy = np.meshgrid((np.arange(grid[0]) + 0.5) * W / grid[0], (np.arange(grid[1]) + 0.5) * H / grid[1])
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    pts = pts[~sup[pts[:, 1].astype(int), pts[:, 0].astype(int)]]
    regions = []
    if len(pts):
        m, s = _masks(plate, pts)
        cand, sc = [], []
        for mm, ss in zip(m, s):
            k = int(np.argmax(ss))
            if ss[k] > 0.7 and 0.0005 * A < mm[k].sum() < 0.4 * A:
                cand.append(mm[k] & ~sup)
                sc.append(float(ss[k]))
        regions = _nms(cand, sc)
    # outside the support: behind it (nearest support pixel below) -> wall; beside / in front -> drop
    dist, lbl = cv2.distanceTransformWithLabels((~sup).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zy, zx = np.nonzero(~((~sup).astype(bool)))  # support pixels, in the label order of DIST_LABEL_PIXEL (row-major)
    near = np.zeros((lbl.max() + 1, 2), np.float32)
    near[1:len(zx) + 1] = np.stack([zx, zy], 1)
    yy, xx = np.mgrid[0:H, 0:W]
    nx, ny = near[lbl, 0], near[lbl, 1]
    dy = (yy - ny) / np.maximum(dist, 1e-3)
    hull = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), cv2.convexHull(np.stack(np.nonzero(sup)[::-1], 1).astype(np.int32)), 1).astype(bool)
    out = ~sup & ~hull & (dist < 0.2 * W)
    lab[out & (dy < -0.5)] = OBSTACLE
    lab[out & (dy >= -0.5)] = DROP
    lab[hull & ~sup] = OBSTACLE  # holes and notches of the support: things standing on it
    edge = cv2.dilate(sup.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~sup
    per = max(int(edge.sum()), 1)
    for r in regions:  # objects standing on the support (inside its hull) and rails enclosing it stop objects
        if r.sum() < 0.0005 * A:
            continue
        on = (r & hull).sum() > 0.6 * r.sum()
        encloses = (cv2.dilate(r.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & edge).sum() > 0.4 * per
        if on or encloses:
            lab[r] = OBSTACLE
    drop = (lab == DROP).astype(np.uint8)  # thin drop slivers (gaps between two supports) are not edges to fall from
    k = max(3, int(0.016 * W)) | 1
    lab[(drop > 0) & ~cv2.morphologyEx(drop, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)).astype(bool)] = UNKNOWN
    lab[sup] = SUPPORT
    if exclude is not None:
        lab[exclude] = SUPPORT
    return lab, comps


def overlay(plate: np.ndarray, lab: np.ndarray, pts: np.ndarray | None = None) -> np.ndarray:
    col = {SUPPORT: (0, 200, 0), OBSTACLE: (230, 40, 40), DROP: (40, 90, 255)}
    out = plate.astype(np.float32).copy()
    for k, c in col.items():
        out[lab == k] = 0.55 * out[lab == k] + 0.45 * np.array(c, np.float32)
    out = out.astype(np.uint8)
    if pts is not None:
        for x, y in pts.astype(int):
            cv2.circle(out, (int(x), int(y)), 3, (255, 255, 0), -1)
    return out
