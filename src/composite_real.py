"""Real-clip compositor v2 (round 6b, after the rater's complaint: blurry / deformed balls, flat inserted shapes).

- Minimal edit: each output frame starts from the ORIGINAL frame; only objects whose predicted position departs from
  their source position (> 1.5 px) are erased (their source footprint, filled by an exemplar copy of nearby surface) and re-pasted at the
  predicted position. Unaffected objects keep their original pixels (sharp, natural blur, original shadows).
- Sprites: per object, the frame where it is fully inside the image, slowest and largest (sharpest, complete), with a
  soft alpha (bilinear upsampling of the 640x360 tracker mask + feathering) instead of an eroded nearest-neighbour mask.
- Inserted object: shaded 3D-looking primitives with a soft contact shadow (sphere with highlight, box with top and
  side faces, plank / stroke as a shaded slab), anti-aliased.
- Depth order (painter's rule of round 5): moved sprites farther than the nearest intervention disc are drawn before the
  inserted object, nearer ones after it; unmoved objects in front of the inserted object are restored on top of it.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

import oracle_sprites as O

DISOCC = os.environ.get("CR_DISOCC") == "1"  # round 18: complete unmoved objects uncovered by a moved occluder
PERSP_YH = None  # round 19: horizon row of the support plane (set by the caller); sprites are scaled with depth
EFFECTS = os.environ.get("CR_EFFECTS") == "1"  # round 18: also erase a moved object's shadow / reflection (see render)

BLUE = np.array([70, 110, 210], np.float32)   # RGB
MAGENTA = np.array([200, 70, 190], np.float32)


def soft_mask(m, W, H, sigma=1.6):
    a = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(cv2.GaussianBlur(a, (0, 0), sigma) * 1.15, 0, 1)


def tight_alpha(m, W, H):
    """Sprite alpha: bilinear upsampling, then a ramp that keeps only the inner part of the soft edge (no background halo)."""
    a = cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), 1.2)
    return np.clip((a - 0.45) / 0.35, 0, 1)


def pick_sprite(video, d, W, H, border=6, t_ref=None):
    area = d["area"]
    ok = np.nonzero(area > 0)[0]
    if not len(ok):
        return None
    if DISOCC:  # round 18: typical size and brightness only (not falling toward the camera, not inside a dark box)
        med = np.median(area[ok])
        lum = {}
        for t in ok[(area[ok] >= 0.75 * med) & (area[ok] <= 1.33 * med)]:
            m = O.full(d["mask"][t], W, H)
            if m.any():
                lum[t] = float(video[t][m].mean())
        if len(lum) >= 3:
            ml = np.median(list(lum.values()))
            typical = [t for t, l in lum.items() if abs(l - ml) <= 0.2 * ml]
            if typical:
                ok = np.array(sorted(typical))
    best, score = None, -1.0
    big = np.percentile(area[ok], 90)
    for t in ok:
        uv = d["uv"][t]
        if np.isnan(uv).any() or area[t] < 0.9 * big:  # complete views only (no partly occluded / clipped frames)
            continue
        m8 = d["mask"][t].astype(np.uint8)
        cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
        if hull <= 0 or m8.sum() / hull < 0.85:  # solid, convex-ish silhouettes (no crescents / bites)
            continue
        a = soft_mask(d["mask"][t], W, H)
        ys, xs = np.nonzero(a > 0.5)
        if not len(xs) or xs.min() < border or ys.min() < border or xs.max() > W - border or ys.max() > H - border:
            continue
        t0, t1 = max(t - 1, ok[0]), min(t + 1, ok[-1])
        sp = np.linalg.norm(np.nan_to_num(d["uv"][t1] - d["uv"][t0])) / max(t1 - t0, 1)
        s = float(area[t]) / (1.0 + sp)
        if t_ref is not None:  # prefer frames near the edit: similar background and lighting behind the object
            s *= float(np.exp(-abs(int(t) - int(t_ref)) / 24.0))
        if s > score:
            best, score = t, s
    if DISOCC:  # round 18: a complete, sharp view of a round object is a round silhouette (not truncated, not
        # stretched by motion blur); among those the slowest / largest. Non-round objects keep the rule above.
        best2, score2 = None, -1.0
        for t in ok:
            uv = d["uv"][t]
            if np.isnan(uv).any():
                continue
            ys, xs = np.nonzero(d["mask"][t])
            if len(xs) < 20:
                continue
            w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            fill = len(xs) / float(w * h)
            if not (0.9 < w / h < 1.11 and 0.7 < fill < 0.85):
                continue
            a = soft_mask(d["mask"][t], W, H)
            ys_, xs_ = np.nonzero(a > 0.5)
            if not len(xs_) or xs_.min() < border or ys_.min() < border or xs_.max() > W - border or ys_.max() > H - border:
                continue
            t0, t1 = max(t - 1, ok[0]), min(t + 1, ok[-1])
            sp = np.linalg.norm(np.nan_to_num(d["uv"][t1] - d["uv"][t0])) / max(t1 - t0, 1)
            s = float(area[t]) / (1.0 + sp) ** 2
            if t_ref is not None:
                s *= float(np.exp(-abs(int(t) - int(t_ref)) / 48.0))
            if s > score2:
                best2, score2 = t, s
        if best2 is not None:
            best = best2
        elif best is not None:  # never seen complete (e.g. resting behind another ball): amodal completion
            return _complete_round(video, d, best, W, H)
        else:  # nothing passes the tests (ragged masks): largest, slowest typical frame, outline from the disc fit
            sc_ = [float(area[t]) / (1.0 + np.linalg.norm(np.nan_to_num(d["uv"][min(t + 1, ok[-1])] - d["uv"][max(t - 1, ok[0])])) / 2)
                   for t in ok]
            best = int(ok[int(np.argmax(sc_))])
    if best is None:
        return None
    m8 = d["mask"][best].astype(np.uint8)
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(m8, cnts, -1, 1, -1)  # fill holes (specular highlights the tracker left out)
    if DISOCC:  # round 18: a ball's mask often carries a shadow wedge below it; use the disc of its upper contour
        mf = O.full(m8, W, H)
        disc = _ball_disc(mf)
        r_med = float(np.sqrt(np.median(area[area > 0]) / np.pi))
        if disc is None:  # blurred contour: a roundish mask still gets a disc of the track's median radius, top-anchored
            ys_, xs_ = np.nonzero(mf)
            if len(xs_) and 0.7 <= (xs_.max() - xs_.min() + 1) / (ys_.max() - ys_.min() + 1) <= 1.45:
                disc = ((xs_.min() + xs_.max()) / 2.0, ys_.min() + r_med, r_med)
        if disc is not None:
            cx, cy, r = disc
            r = min(r, 1.05 * r_med)  # motion blur widens the mask
            yy, xx = np.mgrid[0:H, 0:W]
            a = np.clip((r + 0.5 - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)) / 1.5, 0, 1).astype(np.float32)
            ys, xs = np.nonzero(a > 0.02)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            return {"rgb": video[best][y0:y1, x0:x1].astype(np.float32), "alpha": a[y0:y1, x0:x1],
                    "off": np.array([x0, y0], float) - d["uv"][best], "y0": float(d["uv"][best][1])}
    a = tight_alpha(m8, W, H)
    ys, xs = np.nonzero(a > 0.02)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return {"rgb": video[best][y0:y1, x0:x1].astype(np.float32), "alpha": a[y0:y1, x0:x1],
            "off": np.array([x0, y0], float) - d["uv"][best], "y0": float(d["uv"][best][1])}


def _ball_disc(m):
    """Least-squares circle through the upper half of the outer contour (the lower half meets the shadow); None
    unless the object is a ball (upper contour within 6% of r of the circle, r close to half the mask width)."""
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    up = c[c[:, 1] <= np.median(c[:, 1])]
    if len(up) < 12:
        return None
    A = np.c_[2 * up[:, 0], 2 * up[:, 1], np.ones(len(up))]
    sol, *_ = np.linalg.lstsq(A, (up ** 2).sum(1), rcond=None)
    cx, cy = sol[0], sol[1]
    r = float(np.sqrt(max(sol[2] + cx ** 2 + cy ** 2, 1e-6)))
    res = np.abs(np.sqrt(((up - [cx, cy]) ** 2).sum(1)) - r)
    w = c[:, 0].max() - c[:, 0].min() + 1
    if np.median(res) > 0.06 * r or not 0.8 < 2 * r / w < 1.25:
        return None
    return cx, cy, r


def _complete_round(video, d, t, W, H):
    """Round 18: sprite of a round object only ever seen partly occluded. The longer bbox side of the visible mask is
    the diameter (the occluder cuts the other side); the disc is completed by point reflection through its centre,
    then by vertical / horizontal mirroring, of visible pixels. Placed relative to the visible centroid as usual."""
    m = O.full(d["mask"][t], W, H)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = cv2.drawContours(np.zeros((H, W), np.uint8), cnts, -1, 1, -1).astype(bool)
    ys, xs = np.nonzero(m)
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    r = min(max(w, h) / 2.0, 1.05 * float(np.sqrt(np.median(d["area"][d["area"] > 0]) / np.pi)))  # blur widens masks
    cx, cy = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0
    span = lambda a: int(a.sum())
    if w > h:  # cut at the top or bottom: the round (narrow) end is uncut, the centre is r from it
        cy = ys.min() + r if span(m[ys.min() + 2]) < span(m[ys.max() - 2]) else ys.max() - r
    elif h > w:
        cx = xs.min() + r if span(m[:, xs.min() + 2]) < span(m[:, xs.max() - 2]) else xs.max() - r
    fr = video[t].astype(np.float32)
    x0, y0 = int(np.floor(cx - r)) - 2, int(np.floor(cy - r)) - 2
    x1, y1 = int(np.ceil(cx + r)) + 3, int(np.ceil(cy + r)) + 3
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    rgb = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    ok = np.zeros(disc.shape, bool)
    inb = lambda X, Y: (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
    for mx, my in ((1, 1), (-1, -1), (1, -1), (-1, 1)):  # identity, point reflection, vertical, horizontal mirror
        X = np.round(cx + mx * (xx - cx)).astype(int)
        Y = np.round(cy + my * (yy - cy)).astype(int)
        good = disc & ~ok & inb(X, Y)
        good[good] = m[Y[good], X[good]]
        rgb[good] = fr[Y[good], X[good]]
        ok |= good
    alpha = np.clip((r + 0.5 - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)) / 1.5, 0, 1) * ok
    return {"rgb": rgb, "alpha": alpha.astype(np.float32), "off": np.array([x0, y0], float) - d["uv"][t], "y0": float(d["uv"][t][1])}


def fill_region(fr, E, avoid):
    """Exemplar fill (round 6b): replace region E with a shifted copy of the same frame -- the candidate offset whose
    shifted ring best matches E's surroundings and whose source region does not touch any object (`avoid`). Works on
    textured planar surfaces (table tops) where a clean plate has no background (objects present in every frame)."""
    H, W = E.shape
    ys, xs = np.nonzero(E)
    if not len(xs):
        return
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    w, h = x1 - x0, y1 - y0
    ring = cv2.dilate(E.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~E
    ry, rx = np.nonzero(ring)
    best, cost = None, np.inf
    f32 = fr.astype(np.float32)
    for k in (1.1, 1.6, 2.2, 3.0):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
            ox, oy = int(round(dx * k * w)), int(round(dy * k * h))
            if x0 + ox < 0 or x1 + ox > W or y0 + oy < 0 or y1 + oy > H:
                continue
            if avoid[y0 + oy:y1 + oy, x0 + ox:x1 + ox][E[y0:y1, x0:x1]].any():
                continue
            ry2, rx2 = ry + oy, rx + ox
            okr = (ry2 >= 0) & (ry2 < H) & (rx2 >= 0) & (rx2 < W)
            if okr.mean() < 0.9:
                continue
            c = float(np.abs(f32[ry2[okr], rx2[okr]] - f32[ry[okr], rx[okr]]).mean()) + 0.02 * (abs(ox) + abs(oy))
            if c < cost:
                best, cost = (ox, oy), c
    if best is None:
        return False
    ox, oy = best
    src = np.roll(fr, (-oy, -ox), (0, 1))
    m = (cv2.dilate(E.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255)
    my, mx = np.nonzero(m)
    touches = (ring & avoid).mean() > 0.03  # Poisson would pull a neighbouring object's colours into the patch
    if not touches and mx.min() > 1 and my.min() > 1 and mx.max() < W - 2 and my.max() < H - 2:
        try:  # Poisson blending: the copied texture takes the brightness of E's surroundings (lighting gradients)
            centre = (int((mx.min() + mx.max() + 1) // 2), int((my.min() + my.max() + 1) // 2))
            fr[:] = cv2.seamlessClone(np.ascontiguousarray(src), np.ascontiguousarray(fr), m, centre, cv2.NORMAL_CLONE)
            return True
        except cv2.error:
            pass
    clean = ~avoid[ry, rx]  # fallback: copy with a brightness offset measured on the object-free part of the ring
    if clean.sum() < 10:
        clean = np.ones_like(clean)
    off = (f32[ry[clean], rx[clean]].mean(0) - src.astype(np.float32)[ry[clean], rx[clean]].mean(0))
    a = np.maximum(cv2.GaussianBlur(E.astype(np.float32), (0, 0), 2.0), E.astype(np.float32))[..., None]
    fr[:] = (a * (src.astype(np.float32) + off) + (1 - a) * f32).clip(0, 255).astype(np.uint8)
    return True


import os as _os
PLATE_FIRST = _os.environ.get("CR_PLATE_FIRST", "0") == "1"  # round 17: fill vacated regions from the clean plate
GROW = int(_os.environ.get("CR_GROW", "25"))  # round 17: erase footprint dilation (px)


def footprint(m, W, H, grow=25):
    """Erase region of an object: upsampled mask, holes filled, generously dilated (tracker masks run small)."""
    f = O.full(m, W, H).astype(np.uint8)
    cnts, _ = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(f, cnts, -1, 1, -1)
    return cv2.dilate(f, np.ones((grow, grow), np.uint8)).astype(bool)


def paste(fr, sp, pos):
    if PERSP_YH is not None and "y0" in sp and sp["y0"] - PERSP_YH > 1:
        s = float(np.clip((pos[1] - PERSP_YH) / (sp["y0"] - PERSP_YH), 0.3, 3.0))
        if abs(s - 1) > 0.03:  # round 19: apparent size follows depth on the support plane
            sz = (max(1, int(round(sp["alpha"].shape[1] * s))), max(1, int(round(sp["alpha"].shape[0] * s))))
            sp = {"rgb": cv2.resize(sp["rgb"], sz, interpolation=cv2.INTER_LINEAR),
                  "alpha": cv2.resize(sp["alpha"], sz, interpolation=cv2.INTER_LINEAR), "off": sp["off"] * s}
    h, w = sp["alpha"].shape
    x0, y0 = (pos + sp["off"]).round().astype(int)
    H, W = fr.shape[:2]
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if xa >= xb or ya >= yb:
        return
    a = sp["alpha"][ya - y0:yb - y0, xa - x0:xb - x0, None]
    reg = fr[ya:yb, xa:xb].astype(np.float32)
    fr[ya:yb, xa:xb] = (a * sp["rgb"][ya - y0:yb - y0, xa - x0:xb - x0] + (1 - a) * reg).clip(0, 255).astype(np.uint8)


def _align(frame, vis_mask, sp, uv, r):
    """Centre at which the complete sprite best matches the visible part of a partly occluded object (round 18):
    the visible-mask centroid is biased away from the occluder, so search +-0.8 r for the lowest colour error on
    pixels that are both visible and inside the sprite."""
    h, w = sp["alpha"].shape
    H, W = frame.shape[:2]
    best, cost = None, np.inf
    R = max(int(0.8 * r), 2)
    for dy in range(-R, R + 1, 2):
        for dx in range(-R, R + 1, 2):
            c = np.asarray(uv, float) + (dx, dy)
            x0, y0 = (c + sp["off"]).round().astype(int)
            if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H:
                continue
            sel = (sp["alpha"] > 0.5) & vis_mask[y0:y0 + h, x0:x0 + w]
            if sel.sum() < 0.25 * (sp["alpha"] > 0.5).sum():
                continue
            e = float(np.abs(frame[y0:y0 + h, x0:x0 + w].astype(np.float32) - sp["rgb"])[sel].mean())
            e += 40.0 * (1 - sel.sum() / max(vis_mask[y0:y0 + h, x0:x0 + w].sum(), 1))  # cover the visible part
            if e < cost:
                best, cost = c, e
    return best


def _blend(fr, layer_rgb, alpha):
    a = alpha[..., None]
    fr[:] = (a * layer_rgb + (1 - a) * fr.astype(np.float32)).clip(0, 255).astype(np.uint8)


def _shadow(fr, mask, offset, strength=0.45, blur=9.0):
    sh = np.roll(mask.astype(np.float32), (int(offset[1]), int(offset[0])), (0, 1))
    sh = cv2.GaussianBlur(sh, (0, 0), max(float(blur), 1.0)) * strength
    fr[:] = (fr.astype(np.float32) * (1 - sh[..., None])).clip(0, 255).astype(np.uint8)


def _aa_poly(poly, H, W):
    m = np.zeros((H * 2, W * 2), np.uint8)
    cv2.fillPoly(m, [np.round(poly * 2).astype(np.int32)], 255, cv2.LINE_AA)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _draw_insert_raw(fr, iv, shift, discs_for, tint):
    """Shaded primitive for the inserted object (RGB frame, in place)."""
    H, W = fr.shape[:2]
    x, y = iv["position_xy"][0] + shift[0], iv["position_xy"][1] + shift[1]
    s = iv["size"]
    if iv["type"] == "ball":
        r = float(s["radius"])
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d2 = ((xx - x) ** 2 + (yy - y) ** 2) / (r * r)
        inside = np.clip((1.0 - d2) * r / 1.5, 0, 1)
        _shadow(fr, inside > 0.5, (0.05 * r, 0.45 * r), 0.6, 0.2 * r)  # contact shadow under the ball
        _shadow(fr, inside > 0.5, (0.3 * r, 0.6 * r), 0.3, 0.5 * r)
        nz = np.sqrt(np.clip(1 - d2, 0, 1))
        lx, ly, lz = -0.45, -0.6, 0.66
        lam = np.clip((xx - x) / r * lx + (yy - y) / r * ly + nz * lz, 0, 1)
        spec = lam ** 24
        col = (BLUE * tint)[None, None] * (0.35 + 0.75 * lam[..., None]) + 255 * 0.5 * spec[..., None]
        _blend(fr, col, inside)
        return
    if iv["type"] == "box":
        w, h = float(s["w"]), float(s["h"])
        top_h = 0.35 * h
        front = np.array([[x - w / 2, y - h / 2 + top_h], [x + w / 2, y - h / 2 + top_h], [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]])
        top = np.array([[x - w / 2, y - h / 2 + top_h], [x - w / 2 + 0.15 * w, y - h / 2], [x + w / 2 + 0.15 * w, y - h / 2], [x + w / 2, y - h / 2 + top_h]])
        side = np.array([[x + w / 2, y - h / 2 + top_h], [x + w / 2 + 0.15 * w, y - h / 2], [x + w / 2 + 0.15 * w, y + h / 2 - top_h], [x + w / 2, y + h / 2]])
        sm = np.zeros((H, W), np.uint8)
        for poly in (front, top, side):
            cv2.fillPoly(sm, [np.round(poly).astype(np.int32)], 1)
        _shadow(fr, sm > 0, (0.03 * w, 0.06 * h), 0.55, 0.03 * (w + h))  # contact shadow
        _shadow(fr, sm > 0, (0.15 * w, 0.2 * h), 0.3, 0.12 * (w + h))  # soft cast shadow
        for poly, shade in ((top, 1.15), (side, 0.6), (front, 0.85)):
            _blend(fr, np.broadcast_to(np.minimum(BLUE * tint * shade, 255), (H, W, 3)), _aa_poly(poly, H, W))
        return
    dl, _ = discs_for(iv)  # plank / stroke: shaded slab along the disc chain
    pts = np.array([(px + shift[0], py + shift[1]) for px, py, _ in dl])
    r = float(np.median([rr for _, _, rr in dl]))
    m = np.zeros((H * 2, W * 2), np.uint8)
    cv2.polylines(m, [np.round(pts * 2).astype(np.int32)], False, 255, max(2, int(round(4 * r))), cv2.LINE_AA)
    a = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    _shadow(fr, a > 0.5, (0.1 * r, 0.5 * r), 0.55, 0.4 * r)
    _shadow(fr, a > 0.5, (0.4 * r, 0.9 * r), 0.3, 1.0 * r)
    top = np.zeros((H * 2, W * 2), np.uint8)
    cv2.polylines(top, [np.round((pts - [0, 0.45 * r]) * 2).astype(np.int32)], False, 255, max(2, int(round(1.6 * r))), cv2.LINE_AA)
    at = cv2.resize(top, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 * a
    _blend(fr, np.broadcast_to(MAGENTA * tint * 0.75, (H, W, 3)), a)
    _blend(fr, np.broadcast_to(np.minimum(MAGENTA * tint * 1.25, 255), (H, W, 3)), at)


_R25 = None


def r25_paste(fr):
    """round 25: alpha-composite the image-model patch (R25_PATCH: full-frame rgb + alpha) onto fr in place"""
    global _R25
    if _R25 is None:
        z = np.load(os.environ["R25_PATCH"])
        _R25 = (z["rgb"], z["alpha"].astype(np.float32))
    rgb, a = _R25
    if rgb.shape[:2] != fr.shape[:2]:
        rgb = cv2.resize(rgb, (fr.shape[1], fr.shape[0]), interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, (fr.shape[1], fr.shape[0]), interpolation=cv2.INTER_AREA)
    fr[:] = (a[..., None] * rgb + (1 - a[..., None]) * fr.astype(np.float32)).clip(0, 255).astype(np.uint8)


def draw_insert(fr, iv, shift, discs_for):
    """Shaded primitive, harmonised with the clip (round 6b): colour scaled to the local surface brightness and
    desaturated, contact + cast shadows, and the clip's own softness and grain applied to the inserted pixels."""
    if os.environ.get("R25_PATCH"):  # round 25: paste a real (image-model) object instead of the shaded primitive
        if os.environ.get("R25_BG") == "1":  # delete / replace: the patch was drawn as background in render()
            return
        r25_paste(fr)
        return
    H, W = fr.shape[:2]
    x, y = int(iv["position_xy"][0] + shift[0]), int(iv["position_xy"][1] + shift[1])
    win = fr[max(y - 80, 0):y + 80, max(x - 120, 0):x + 120].astype(np.float32)
    lum = float(win.mean()) if win.size else 128.0
    tint = np.clip(lum / 175.0, 0.55, 1.05)
    before = fr.copy()
    _draw_insert_raw(fr, iv, shift, discs_for, tint)
    g = fr.astype(np.float32).mean(-1, keepdims=True)
    fr[:] = (0.75 * fr.astype(np.float32) + 0.25 * g).clip(0, 255).astype(np.uint8)  # desaturate (also the shadows)
    changed = np.abs(fr.astype(np.int16) - before.astype(np.int16)).max(-1) > 2
    if changed.any():
        soft = cv2.GaussianBlur(fr, (0, 0), 0.9)
        hp = before.astype(np.float32) - cv2.GaussianBlur(before, (0, 0), 1.5).astype(np.float32)
        sigma = float(np.median(np.abs(hp))) * 1.4826 + 0.5  # clip grain level
        rng = np.random.default_rng()  # fresh grain every frame, like the clip
        noisy = soft.astype(np.float32) + rng.normal(0, sigma, soft.shape)
        a = cv2.GaussianBlur(changed.astype(np.float32), (0, 0), 1.0)[..., None]
        fr[:] = (a * noisy + (1 - a) * before.astype(np.float32)).clip(0, 255).astype(np.uint8)
    # restore the desaturation outside the edited region
    fr[~changed] = before[~changed]


def _smooth(x, sigma=1.5):
    """Gaussian smoothing along time of a (T, 2) array (edges held)."""
    k = np.exp(-0.5 * (np.arange(-4, 5) / sigma) ** 2); k /= k.sum()
    p = np.pad(x, ((4, 4), (0, 0)), mode="edge")
    return np.stack([np.convolve(p[:, c], k, mode="valid") for c in range(2)], -1)


def render(video, idx, raw, pred, iv, static, t_e, plate, discs, ins_key, discs_for):
    """Round 6c. Per object, on the 24 fps timeline:
    - correction c(t) = pred(t) - filled source(t) is smoothed in time (all methods alike; removes frame-to-frame
      flicker of the regressors);
    - an object counts as moved once |c| exceeds max(3 px, 0.2 r) and stays moved (hysteresis; static launchers etc.
      with tiny predicted offsets are left as filmed);
    - unmoved objects keep the original pixels, including frames where the source does not show them (no object is
      ever drawn where the source has none unless it was moved there);
    - moved objects not visible in the source at t whose prediction still follows the source (|c| < threshold) are not
      drawn (no balls frozen at the frame edge after the source ball has left);
    - painter's order against the inserted object and between moved sprites and unmoved objects in front of them."""
    from tracks import fill, _radius
    H, W = video.shape[1:3]
    vid = video[idx].copy()
    sprites = {n: pick_sprite(video, d, W, H, t_ref=idx[t_e]) for n, d in raw.items()}
    T = len(idx)
    src, ps, thr, vis, rad = {}, {}, {}, {}, {}
    for n, d in raw.items():
        if n not in pred:
            continue
        uv = d["uv"][idx].astype(np.float64).copy()
        uv[d["area"][idx] <= 0] = np.nan
        vis[n] = d["area"][idx] > 0
        src[n] = fill(uv)
        c = np.nan_to_num(fill(np.asarray(pred[n], np.float64)) - src[n])
        c[t_e:] = _smooth(c[t_e:])
        ps[n] = src[n] + c
        thr[n] = max(3.0, 0.2 * float(_radius(d["area"])))
        rad[n] = float(_radius(d["area"]))
    ins_tr = fill(np.asarray(pred[ins_key], np.float64))
    big_area = {n: float(np.percentile(d["area"][d["area"] > 0], 98)) if (d["area"] > 0).any() else 0.0 for n, d in raw.items()}
    moved_since = {n: next((j for j in range(t_e, T) if np.linalg.norm(ps[n][j] - src[n][j]) > thr[n]), None) for n in ps}
    r25_erase, r25_bg = os.environ.get("R25_ERASE"), os.environ.get("R25_BG") == "1"
    if r25_bg:  # round 25 delete / replace: the edited frame's background (object removed or swapped) goes into the plate
        plate = plate.copy()
        r25_paste(plate)
    for j in range(t_e, T):
        t = idx[j]
        fr = video[t].copy()
        if r25_erase in raw and raw[r25_erase]["area"][t] > 0:  # round 25 delete / replace: the removed object's
            er = footprint(raw[r25_erase]["mask"][t], W, H, GROW)  # source footprint is replaced by the plate
            a_ = np.maximum(cv2.GaussianBlur(er.astype(np.float32), (0, 0), 3.0), er.astype(np.float32))[..., None]
            fr[:] = (a_ * plate.astype(np.float32) + (1 - a_) * fr.astype(np.float32)).clip(0, 255).astype(np.uint8)
        if r25_bg:
            r25_paste(fr)
        shift = (0.0, 0.0) if static else tuple(ins_tr[j] - ins_tr[t_e])
        dd = np.array([(x + shift[0], y + shift[1]) for x, y, _ in discs])

        def behind(p):
            return p[1] < dd[int(np.argmin(np.linalg.norm(dd - p, axis=-1))), 1]

        moved, still = [], []
        erased = np.zeros((H, W), bool)
        avoid = np.zeros((H, W), bool)
        fps_ = {}
        for n, d in raw.items():
            if d["area"][t] > 0:
                fps_[n] = footprint(d["mask"][t], W, H, 31)
                avoid |= fps_[n]
        for n in ps:
            if moved_since[n] is not None and j >= moved_since[n]:
                d = raw[n]
                er = None
                if d["area"][t] > 0:  # erase the source footprint: exemplar fill, clean plate as fallback
                    er = footprint(d["mask"][t], W, H, GROW)
                elif PLATE_FIRST and np.isfinite(src[n][j]).all():  # round 17: tracker lost it (blur, reflection):
                    er = np.zeros((H, W), np.uint8)  # erase a disc at the interpolated source position anyway
                    cv2.circle(er, (int(round(src[n][j][0])), int(round(src[n][j][1]))), int(round(1.6 * rad[n] + GROW / 2)), 1, -1)
                    er = er.astype(bool)
                    if not er.any():
                        er = None
                if er is not None:
                    erased |= er
                    if PLATE_FIRST:  # round 17: the temporal-median plate first (static camera), feathered edge
                        ring_ = cv2.dilate(er.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~er & ~avoid
                        off = (fr[ring_].astype(np.float32).mean(0) - plate[ring_].astype(np.float32).mean(0)) if ring_.sum() > 20 else 0.0
                        a_ = np.maximum(cv2.GaussianBlur(er.astype(np.float32), (0, 0), 3.0), er.astype(np.float32))
                        if EFFECTS and np.isfinite(src[n][j]).all():
                            # near the vacated position every pixel that differs from the plate is the object's own
                            # effect (shadow, reflection, darkened translucent surface; static camera): soft-replace it
                            zone = np.zeros((H, W), np.uint8)
                            cv2.circle(zone, (int(round(src[n][j][0])), int(round(src[n][j][1]))), int(round(3.0 * rad[n])), 1, -1)
                            if j > 0 and np.isfinite(src[n][j - 1]).all():  # round 19: fast objects leave a blur trail
                                cv2.line(zone, tuple(int(round(v)) for v in src[n][j - 1]), tuple(int(round(v)) for v in src[n][j]),
                                         1, int(round(4.0 * rad[n])))
                            others = np.zeros((H, W), bool)
                            for m_, f_ in fps_.items():
                                if m_ != n:
                                    others |= f_
                            zb = zone.astype(bool)
                            ring2 = cv2.dilate(zone, np.ones((21, 21), np.uint8)).astype(bool) & ~zb & ~avoid
                            # exposure offset on a ring just outside the zone (the footprint ring sits in the shadow)
                            off2 = (fr[ring2].astype(np.float32).mean(0) - plate[ring2].astype(np.float32).mean(0)) if ring2.sum() > 50 else off
                            zone = cv2.GaussianBlur((zb & ~others).astype(np.float32), (0, 0), 4.0)
                            dif = np.abs(fr.astype(np.float32) - (plate.astype(np.float32) + off2)).max(-1)
                            w_ = cv2.GaussianBlur(np.clip((dif - 2.0) / 6.0, 0, 1), (0, 0), 4.0)
                            w_ = w_ * zone
                            fr[:] = (w_[..., None] * (plate.astype(np.float32) + off2) + (1 - w_[..., None]) * fr.astype(np.float32)).clip(0, 255).astype(np.uint8)
                            off = off2  # one exposure offset for the zone and the footprint (no seam between them)
                        a_ = a_[..., None]
                        fr[:] = (a_ * (plate.astype(np.float32) + off) + (1 - a_) * fr.astype(np.float32)).clip(0, 255).astype(np.uint8)
                    elif not fill_region(fr, er, avoid & ~er):
                        fr[er] = plate[er]
                follows = np.linalg.norm(ps[n][j] - src[n][j]) <= thr[n]
                if not vis[n][j] and follows:
                    continue  # off-screen / lost in the source and the prediction agrees: draw nothing
                moved.append(n)
            elif vis[n][j]:
                still.append(n)
        order = sorted([n for n in moved if sprites.get(n) is not None], key=lambda n: ps[n][j, 1])
        if DISOCC and erased.any():  # round 18: an unmoved object partly hidden by a moved one is completed
            for n in still:
                d = raw[n]
                if sprites.get(n) is None or d["area"][t] >= 0.85 * big_area[n]:
                    continue
                m_t = O.full(d["mask"][t], W, H)
                near = cv2.dilate(m_t.astype(np.uint8), np.ones((int(rad[n]) | 1, int(rad[n]) | 1), np.uint8)).astype(bool)
                if not (near & erased).any():
                    continue
                c = _align(video[t], m_t, sprites[n], d["uv"][t], rad[n])
                if c is not None:
                    paste(fr, sprites[n], c)

        def restore_front(sel):
            for n in still:  # unmoved objects in front of a moved sprite that overlaps them stay on top
                d = raw[n]
                p = d["uv"][t]
                if any(ps[m][j, 1] < p[1] and np.linalg.norm(ps[m][j] - p) < 1.6 * (thr[m] + thr[n]) / 0.2 for m in sel):
                    a = soft_mask(d["mask"][t], W, H)[..., None]
                    fr[:] = (a * video[t].astype(np.float32) + (1 - a) * fr.astype(np.float32)).clip(0, 255).astype(np.uint8)

        back = [n for n in order if behind(ps[n][j])]
        for n in back:
            paste(fr, sprites[n], ps[n][j])
        restore_front(back)
        draw_insert(fr, iv, shift, discs_for)
        for n in still:  # unmoved objects in front of the inserted object stay visible
            d = raw[n]
            if not behind(d["uv"][t]):
                a = soft_mask(d["mask"][t], W, H)[..., None]
                fr[:] = (a * video[t].astype(np.float32) + (1 - a) * fr.astype(np.float32)).clip(0, 255).astype(np.uint8)
        front = [n for n in order if n not in back]
        for n in front:
            paste(fr, sprites[n], ps[n][j])
        restore_front(front)
        vid[j] = fr
    return vid
