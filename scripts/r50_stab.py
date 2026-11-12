"""Round 50 camera-motion compensation (no GPU). H[k] maps frame-11 pixels to frame-k pixels, estimated from the frames
only (SIFT on frame 11 and frame k, ratio test, RANSAC homography); the camera path is never used here.
  homographies(v, ignore=None) -> (96, 3, 3)
  warp_paste(src, ed11, m11, H) -> frames with the frame-11 edit carried into every frame by H
  stabilize(v, H) -> frames warped into frame-11 coordinates (+ validity masks)
  check(): estimated vs true H on the round-50a windows (true path from cam.json), median / max corner error in px."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path("/path/to/project")
W, Hh = 960, 544


def homographies(v, ignore=None):
    sift = cv2.SIFT_create(4000)
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in v]
    msk = None
    if ignore is not None:
        msk = np.full((Hh, W), 255, np.uint8)
        x0, y0, x1, y1 = [int(round(a)) for a in ignore]
        msk[max(0, y0):y1, max(0, x0):x1] = 0
    k11, d11 = sift.detectAndCompute(g[11], msk)
    bf = cv2.BFMatcher()
    H = np.zeros((len(v), 3, 3))
    fails = 0
    for k in range(len(v)):
        if k == 11:
            H[k] = np.eye(3)
            continue
        kk, dk = sift.detectAndCompute(g[k], None)
        good = [] if dk is None or len(kk) < 2 else [m for m, n in bf.knnMatch(d11, dk, k=2) if m.distance < 0.75 * n.distance]
        h = None
        if len(good) >= 4:   # round 58f: fewer than 4 matches (blank / blurred frame) used to raise; now it falls back
            a = np.float32([k11[m.queryIdx].pt for m in good])
            b = np.float32([kk[m.trainIdx].pt for m in good])
            h, _ = cv2.findHomography(a, b, cv2.RANSAC, 2.0, maxIters=5000, confidence=0.999)
        if h is None:
            fails += 1
        H[k] = h if h is not None else (H[k - 1] if k > 0 else np.eye(3))
    homographies.last_fails = fails
    if fails:
        print(f"homographies: {fails} frame(s) without an estimate kept the previous frame's", flush=True)
    return H


def _sim(sift, bf, ga, gb, thr=1.5):
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    good = [m for m, n in bf.knnMatch(da, db, k=2) if m.distance < 0.8 * n.distance]
    a = np.float32([ka[m.queryIdx].pt for m in good])
    b = np.float32([kb[m.trainIdx].pt for m in good])
    w, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=thr, maxIters=5000,
                                         confidence=0.999)
    return (np.vstack([w, [0, 0, 1]]) if w is not None else None), int(inl.sum()) if inl is not None else 0


def homographies_sim(v, chain=True):
    """similarity model (rotation, scale, translation) by SIFT + RANSAC; chain=True estimates consecutive frames and
    composes them outward from frame 11 (more matches, same blur), chain=False maps frame 11 to k directly"""
    sift, bf = cv2.SIFT_create(4000), cv2.BFMatcher()
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in v]
    H = np.zeros((len(v), 3, 3))
    H[11] = np.eye(3)
    for order, step in ((range(12, len(v)), -1), (range(10, -1, -1), 1)):
        for k in order:
            ref = k + step if chain else 11
            h, n = _sim(sift, bf, g[ref], g[k])
            if h is None or n < 12:                    # too few inliers: keep the neighbour's estimate
                H[k] = H[k + step]
                continue
            H[k] = h @ H[ref] if chain else h
    return H


def smooth(H, win=5):
    """running median of the similarity parameters (a, b, tx, ty) over `win` frames, frame 11 kept at identity"""
    p = np.stack([H[:, 0, 0], H[:, 1, 0], H[:, 0, 2], H[:, 1, 2]], 1)
    q = p.copy()
    r = win // 2
    for k in range(len(H)):
        q[k] = np.median(p[max(0, k - r):k + r + 1], 0)
    out = np.zeros_like(H)
    out[:, 0, 0], out[:, 1, 1], out[:, 1, 0], out[:, 0, 1] = q[:, 0], q[:, 0], q[:, 1], -q[:, 1]
    out[:, 0, 2], out[:, 1, 2], out[:, 2, 2] = q[:, 2], q[:, 3], 1
    out[11] = np.eye(3)
    return out


def camera(v):
    """the round-50 estimator (chosen on the 50a camera-truth check, stab_check.json): similarity frame 11 -> k by
    SIFT + RANSAC, each frame matched to frame 11 directly; no smoothing (the 5-frame median lagged the shake)"""
    return drop_jumps(homographies_sim(v, chain=False))


def drop_jumps(H, tol=20.0):
    """a frame whose corners land > tol px from the median of its +-2 neighbours is a failed match: replace it by the
    mean of its nearest good neighbours (frame 11 is never touched)"""
    c = np.array([[0, 0, 1], [W, 0, 1], [0, Hh, 1], [W, Hh, 1]], float).T
    pts = np.stack([(h @ c)[:2] / (h @ c)[2] for h in H])
    bad = []
    for k in range(len(H)):
        nb = [j for j in range(max(0, k - 2), min(len(H), k + 3)) if j != k]
        if k != 11 and np.abs(pts[k] - np.median(pts[nb], 0)).max() > tol:
            bad.append(k)
    out = H.copy()
    good = [k for k in range(len(H)) if k not in bad]
    for k in bad:
        lo, hi = max([j for j in good if j < k], default=None), min([j for j in good if j > k], default=None)
        out[k] = H[lo] if hi is None else H[hi] if lo is None else (H[lo] + H[hi]) / 2
    return out


def homographies_ecc(v, sc=0.5):
    """intensity alignment (ECC, affine) of every frame to frame 11, walking outward from 11 and starting each frame
    from its neighbour's estimate; works on low-texture walls where SIFT fails. Returns full-res 3x3 maps 11 -> k."""
    g = [cv2.GaussianBlur(cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), None, fx=sc, fy=sc), (5, 5), 0)
         .astype(np.float32) for f in v]
    S = np.diag([sc, sc, 1.0])
    H = np.zeros((len(v), 3, 3))
    H[11] = np.eye(3)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    for order in (range(12, len(v)), range(10, -1, -1)):
        prev = np.eye(3)
        for k in order:
            w = (S @ prev @ np.linalg.inv(S))[:2].astype(np.float32)
            try:
                _, w = cv2.findTransformECC(g[11], g[k], w, cv2.MOTION_AFFINE, crit, None, 5)
            except cv2.error:
                pass
            h = np.linalg.inv(S) @ np.vstack([w, [0, 0, 1]]) @ S
            H[k] = prev = h
    return H


def warp(img, h, interp=cv2.INTER_LINEAR):
    return cv2.warpPerspective(img, h, (W, Hh), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def warp_paste(src, ed11, m11, H):
    """none[k] = W_k(m) * W_k(ed11) + (1 - W_k(m)) * src[k]; m11 float (H, W, 1) in [0, 1]"""
    out = np.empty_like(src)
    for k in range(len(src)):
        # replicate the mask past the frame-11 border too: an edit touching the edge of frame 11 must also cover the
        # part of the object that frame 11 does not show (amendment 11-10, P141null's yellow sliver in frames 0-6)
        m = cv2.warpPerspective(m11[..., 0], H[k], (W, Hh), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)[..., None]
        e = warp(ed11, H[k]).astype(np.float32)
        out[k] = (m * e + (1 - m) * src[k].astype(np.float32)).round().clip(0, 255).astype(np.uint8)
    return out


def stabilize(v, H):
    ones = np.ones((Hh, W), np.float32)
    st = np.stack([cv2.warpPerspective(f, np.linalg.inv(h), (W, Hh), borderMode=cv2.BORDER_REPLICATE)
                   for f, h in zip(v, H)])
    ok = np.stack([cv2.warpPerspective(ones, np.linalg.inv(h), (W, Hh)) > 0.99 for h in H])
    return st, ok


def true_h(cam, k):
    """frame-11 -> frame-k map implied by the camera path (round-50a only, for the check)"""
    def A(i):  # base -> frame i
        s = cam["s"][i]
        return np.array([[1 / s, 0, -(cam["cx"][i] - 480 * s) / s], [0, 1 / s, -(cam["cy"][i] - 272 * s) / s], [0, 0, 1]])
    return A(k) @ np.linalg.inv(A(11))


def corner_err(h1, h2):
    c = np.array([[0, 0, 1], [W, 0, 1], [0, Hh, 1], [W, Hh, 1], [W / 2, Hh / 2, 1]], float).T
    a, b = h1 @ c, h2 @ c
    return float(np.abs(a[:2] / a[2] - b[:2] / b[2]).max())


def check():
    sys.path.insert(0, str(R / "scripts"))
    import r37_run as R37
    res = {}
    for d in sorted((R / "runs/r50/src").iterdir()):
        cam = json.load(open(d / "cam.json"))
        v = R37.read(d / "src.mp4")
        res[d.name] = {}
        for name, fn in (("camera", camera),):
            H = fn(v)
            np.save(d / f"H_{name}.npy", H)
            e = [corner_err(H[k], true_h(cam, k)) for k in range(96)]
            res[d.name][name] = {"median_px": round(float(np.median(e)), 2), "max_px": round(float(np.max(e)), 2),
                                 "prefix_max_px": round(float(np.max(e[:12])), 2)}
        print(d.name, res[d.name], flush=True)
    json.dump(res, open(R / "runs/r50/stab_check.json", "w"), indent=1)


if __name__ == "__main__":
    check()
