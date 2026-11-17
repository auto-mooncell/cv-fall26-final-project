"""Round 136 (pre-registered 7f1b22d): per-frame homography fill on the 21 moving-camera additions that fell back to the
chained similarity model. Direct H(11 -> k) as round 50 where valid (finite, |det| > 1e-6, corners move < one frame
width, >= 40 RANSAC inliers); invalid frames get H(k-1 -> k) @ H(k-1), composed outward from frame 11 (consecutive pair
by the same SIFT + RANSAC; if that fails too, the neighbour's H). Everything else as rounds 58f / 58g:
C = warp_paste(src, Qwen-Image frame-11 edit, its mask blurred 2 px, H); CF = hands back on top (r58g_cf).
-> runs/r136/{C,CF}/<vid>.npz, runs/r136/align.json (old vs new alignment error at the paste spot), runs/r136/hlog.json.
usage: python r136.py [vid ...]   (copies split by claims)"""
import json, os, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r50_stab as R50  # noqa: E402
import r58g_fg as G  # noqa: E402
O = R / "runs/r136"
W, Hh = 960, 544
BASES = {"runs/r58f": R / "runs/r58g", "runs/r69/add": R / "runs/r69/add"}   # base -> where its hand masks (fg/) live


def vids():
    out = {}
    for b in BASES:
        for v in json.load(open(R / b / "homography_fallback.json")):
            out[v] = b
    return dict(sorted(out.items()))


def _h(sift, bf, ka, da, gb, ratio=0.75):
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(kb) < 2:
        return None, 0
    good = [m for m, n in bf.knnMatch(da, db, k=2) if m.distance < ratio * n.distance]
    if len(good) < 4:
        return None, 0
    a = np.float32([ka[m.queryIdx].pt for m in good])
    b = np.float32([kb[m.trainIdx].pt for m in good])
    h, inl = cv2.findHomography(a, b, cv2.RANSAC, 2.0, maxIters=5000, confidence=0.999)
    return h, int(inl.sum()) if inl is not None else 0


def valid(h, n, nmin=40):
    if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-6 or n < nmin:
        return False
    c = np.array([[0, 0, 1], [W, 0, 1], [0, Hh, 1], [W, Hh, 1]], float).T
    q = h @ c
    if np.any(np.abs(q[2]) < 1e-6):
        return False
    return float(np.abs(q[:2] / q[2] - c[:2]).max()) < W


def homs_fill(v, box=None, hand=None):
    """amendment 1 (before any rating): per frame, outward from frame 11, the candidate with the lowest local alignment
    error at the paste spot (err_k below) among: direct H(11 -> k) (>= 12 inliers), the old chained similarity H_sim[k],
    H(k-1 -> k) @ H*(k-1) and S(k-1 -> k) @ H*(k-1) (consecutive homography / similarity); none valid -> H*(k-1)."""
    sift, bf = cv2.SIFT_create(4000), cv2.BFMatcher()
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in v]
    gf = [x.astype(np.float32) for x in g]
    kd = [sift.detectAndCompute(x, None) for x in g]
    Hs = R50.homographies_sim(v)
    x0, y0, x1, y1 = box
    roi = np.zeros((Hh, W), np.float32); roi[y0:y1, x0:x1] = 1
    ones = np.ones((Hh, W), np.float32)

    def err(h, k):
        if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-6:
            return np.inf
        w = cv2.warpPerspective(gf[11], h, (W, Hh))
        ok = (cv2.warpPerspective(roi, h, (W, Hh)) > 0.5) & ~hand[k] & (cv2.warpPerspective(ones, h, (W, Hh)) > 0.99)
        return float(np.abs(w - gf[k])[ok].mean()) if ok.sum() > 200 else np.inf

    H = np.zeros((len(v), 3, 3)); H[11] = np.eye(3)
    src = {11: "I"}
    for order, step in ((range(12, len(v)), -1), (range(10, -1, -1), 1)):
        for k in order:
            ref = k + step
            cand = {}
            h, n = _h(sift, bf, kd[11][0], kd[11][1], g[k])
            if valid(h, n, 12):
                cand["direct"] = h
            cand["sim_chain"] = Hs[k]
            hc, nc = _h(sift, bf, kd[ref][0], kd[ref][1], g[k])
            if valid(hc, nc, 12):
                cand["h_step"] = hc @ H[ref]
            sc, ns = R50._sim(sift, bf, g[ref], g[k])
            if sc is not None and ns >= 12:
                cand["s_step"] = sc @ H[ref]
            e = {c: err(x, k) for c, x in cand.items()}
            best = min(e, key=e.get)
            if not np.isfinite(e[best]):
                H[k], src[k] = H[ref], "copy"
            else:
                H[k], src[k] = cand[best], best
    return H, src


def align_err(v, H, box, hand):
    """median over frames of mean |frame11 warped by H_k - frame k| (grey) inside the paste box, hand pixels excluded"""
    x0, y0, x1, y1 = box
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in v]
    roi = np.zeros((Hh, W), np.float32); roi[y0:y1, x0:x1] = 1
    e = []
    for k in range(len(v)):
        if k == 11:
            continue
        w = cv2.warpPerspective(g[11], H[k], (W, Hh))
        r = cv2.warpPerspective(roi, H[k], (W, Hh)) > 0.5
        ok = r & ~hand[k] & (cv2.warpPerspective(np.ones((Hh, W), np.float32), H[k], (W, Hh)) > 0.99)
        if ok.sum() > 200:
            e.append(float(np.abs(w - g[k])[ok].mean()))
    return float(np.median(e)) if e else None


def main():
    for d in ("C", "CF"):
        (O / d).mkdir(parents=True, exist_ok=True)
    todo = vids()
    if len(sys.argv) > 1:
        todo = {k: todo[k] for k in sys.argv[1:]}
    for vid, b in todo.items():
        dst = O / "CF" / f"{vid}.npz"
        claim = O / f".{vid}.claim"
        if dst.exists():
            continue
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        base = R / b
        s = np.load(base / "src" / f"{vid}.npy")
        ed = np.asarray(Image.open(base / "qedit" / f"{vid}.png").convert("RGB"))
        mk = (np.asarray(Image.open(base / "qedit" / f"{vid}_mask.png").convert("L")) > 127).astype(np.float32)
        mb = cv2.GaussianBlur(mk, (0, 0), 2.0)[..., None]
        Hold = R50.homographies_sim(s)                         # what r58f_prep.homs used for these videos
        c_old = R50.warp_paste(s, ed, mb, Hold)
        c_ref = np.load(base / "C" / f"{vid}.npz")["gen"]
        repro = float(np.abs(c_old.astype(np.int16) - c_ref).max())
        G.O = BASES[b]
        hand = G.load(vid)
        a = np.stack([cv2.GaussianBlur(binary_dilation(f, iterations=3).astype(np.float32), (0, 0), 1.5) for f in hand])[..., None]
        ys, xs = np.nonzero(mk > 0)
        cx, cy, bw, bh = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, (xs.max() - xs.min()) * 1.5, (ys.max() - ys.min()) * 1.5
        box = [int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2)), int(min(W, cx + bw / 2)), int(min(Hh, cy + bh / 2))]
        Hnew, hs = homs_fill(s, box, hand)
        c_new = R50.warp_paste(s, ed, mb, Hnew)
        cf = np.clip(np.round((1 - a) * c_new + a * s), 0, 255).astype(np.uint8)
        rec = {"base": b, "repro_maxdiff_oldC": repro, "frames": {t: sum(1 for x in hs.values() if x == t) for t in ("direct", "sim_chain", "h_step", "s_step", "copy")},
               "err_old": align_err(s, Hold, box, hand), "err_new": align_err(s, Hnew, box, hand)}
        np.savez_compressed(O / "C" / f"{vid}.npz", gen=c_new)
        tmp = str(dst)[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, gen=cf)
        os.replace(tmp, dst)
        lp = O / "align.jsonl"
        with open(lp, "a") as f:
            f.write(json.dumps({"vid": vid, **rec}) + "\n")
        claim.unlink(missing_ok=True)
        print(vid, rec, flush=True)


if __name__ == "__main__":
    main()
