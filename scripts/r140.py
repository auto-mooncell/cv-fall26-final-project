"""Round 140 (pre-registered 3ec1e9c): Copy paste mask limited to the added object. new mask = qmask AND (VLM add_bbox
grown 8 % of its size per side), keeping only components that touch the box shrunk to its central 60 %; homographies as
r58f_prep.homs (round-50 homographies, chained similarity fallback), warp_paste / hands / composite unchanged.
A video is changed if > 3 % of its old mask pixels are removed. -> runs/r140/{C,CF}/<vid>.npz, runs/r140/changed.json"""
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
O = R / "runs/r140"
W, Hh = 960, 544
BASES = {"runs/r58f": R / "runs/r58g", "runs/r69/add": R / "runs/r69/add"}


def homs(s, fb):
    if fb:
        return R50.homographies_sim(s)
    return R50.homographies(s)


def clip(mk, bb):
    x0, y0, x1, y1 = bb
    gx, gy = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
    box = np.zeros_like(mk)
    box[max(0, int(y0 - gy)):int(y1 + gy), max(0, int(x0 - gx)):int(x1 + gx)] = 1
    m = (mk & box).astype(np.uint8)
    core = np.zeros_like(m)
    cx0, cx1 = int(x0 + 0.2 * (x1 - x0)), int(x1 - 0.2 * (x1 - x0))
    cy0, cy1 = int(y0 + 0.2 * (y1 - y0)), int(y1 - 0.2 * (y1 - y0))
    core[cy0:cy1, cx0:cx1] = 1
    n, lab = cv2.connectedComponents(m)
    keep = np.zeros_like(m)
    for k in range(1, n):
        if (core[lab == k]).any():
            keep[lab == k] = 1
    return keep.astype(bool)


def main():
    for d in ("C", "CF"):
        (O / d).mkdir(parents=True, exist_ok=True)
    changed = {}
    for b in BASES:
        base = R / b
        its = json.load(open(base / "items.json"))
        fbs = json.load(open(base / "homography_fallback.json"))
        vlm = json.load(open(base / "vlm.json"))
        for vid in sorted(its):
            mk = np.asarray(Image.open(base / "qedit" / f"{vid}_mask.png").convert("L")) > 127
            bb = vlm[vid].get("add_bbox")
            if not bb:
                changed[vid] = {"base": b, "changed": False, "why": "no add_bbox"}
                continue
            new = clip(mk, bb)
            frac = 1 - new.sum() / max(1, mk.sum())
            rec = {"base": b, "removed_frac": round(float(frac), 3), "changed": bool(frac > 0.03), "kept_px": int(new.sum())}
            if rec["changed"]:
                s = np.load(base / "src" / f"{vid}.npy")
                ed = np.asarray(Image.open(base / "qedit" / f"{vid}.png").convert("RGB"))
                H = homs(s, vid in fbs)
                old = R50.warp_paste(s, ed, cv2.GaussianBlur(mk.astype(np.float32), (0, 0), 2.0)[..., None], H)
                rec["repro_maxdiff_oldC"] = float(np.abs(old.astype(np.int16) - np.load(base / "C" / f"{vid}.npz")["gen"]).max())
                c = R50.warp_paste(s, ed, cv2.GaussianBlur(new.astype(np.float32), (0, 0), 2.0)[..., None], H)
                G.O = BASES[b]
                hand = G.load(vid)
                a = np.stack([cv2.GaussianBlur(binary_dilation(f, iterations=3).astype(np.float32), (0, 0), 1.5) for f in hand])[..., None]
                cf = np.clip(np.round((1 - a) * c + a * s), 0, 255).astype(np.uint8)
                np.savez_compressed(O / "C" / f"{vid}.npz", gen=c)
                np.savez_compressed(O / "CF" / f"{vid}.npz", gen=cf)
                Image.fromarray(new.astype(np.uint8) * 255).save(O / f"{vid}_mask.png")
            changed[vid] = rec
            json.dump(changed, open(O / "changed.json", "w"), indent=1)
            print(vid, rec, flush=True)


if __name__ == "__main__":
    main()
