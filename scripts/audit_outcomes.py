"""Round 22 audit: what consequence do the pair targets show? Background = per-pixel median of the whole SOURCE clip (so a
mover at rest stays foreground; the median of cond + target after t_e absorbs a stopped ball). Mover = the blob nearest
the previous centroid, started from the largest blob at t_e, in target and cond, outside the dilated insert_mask.
Classes: chain (foreground far from the mover appears in the target but not in cond), stop (target mover ends within
STOP_PX of the pasted object while the cond mover at that frame is >= 3 * STOP_PX away or gone), pass (target and cond
centroids within PASS_PX in >= 70 % of the frames where both are visible), deflect (otherwise), unclear (mover not found).
Flags: leave (target mover disappears before the end near the border). Usage: audit_outcomes.py DIR OUT_JSON [--nsh --shard --max]."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path("/path/to/project")
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
from eval_heldout_pairs import foreground  # noqa: E402

OBJ_PAD, MIN_BLOB, STOP_PX, PASS_PX, JUMP, FAR = 5, 25, 18, 15, 70, 25


def blobs(mask):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [(stats[i, cv2.CC_STAT_AREA], cent[i]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_BLOB]


def track(fg, start):
    cs, prev = [], start
    for t in range(len(fg)):
        b = blobs(fg[t])
        if not b or prev is None:
            cs.append(None)
            continue
        d = [np.linalg.norm(c - prev) for _, c in b]
        i = int(np.argmin(d))
        if d[i] <= JUMP:
            cs.append(b[i][1])
            prev = b[i][1]
        else:
            cs.append(None)
    return cs


def at(dmap, p):
    H, W = dmap.shape
    return float(dmap[int(np.clip(p[1], 0, H - 1)), int(np.clip(p[0], 0, W - 1))])


def features(d):
    te = int(d["t_e"])
    src, cond, tgt = (d[k].astype(np.float32) for k in ("source", "cond", "target"))
    m = d["insert_mask"]
    H, W = m.shape
    bg = np.median(src, axis=0)
    k = 2 * OBJ_PAD + 1
    obj = cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    dobj = cv2.distanceTransform((~obj).astype(np.uint8), cv2.DIST_L2, 3) if obj.any() else np.full((H, W), 1e4, np.float32)
    fn, fp = (foreground(v[te:], bg) & ~obj for v in (cond, tgt))
    b0 = blobs(fn[0]) or blobs(fp[0])
    f = {"t_e": te, "n_frames": len(fp)}
    if not b0:
        f.update(cls="unclear", why="no mover at t_e")
        return f
    start = max(b0, key=lambda x: x[0])[1]
    ct, cn = track(fp, start), track(fn, start)
    vt = [t for t, c in enumerate(ct) if c is not None]
    vn = [t for t, c in enumerate(cn) if c is not None]
    f["n_tgt"], f["n_cond"] = len(vt), len(vn)
    if len(vt) < 3:
        f.update(cls="unclear", why="target mover lost")
        return f
    tl = vt[-1]
    pt = ct[tl]
    f["last_vis_tgt"] = tl
    f["leave"] = bool(tl < len(fp) - 3 and (min(pt[0], W - pt[0], pt[1], H - pt[1]) < 40))
    f["end_dist_obj_px"] = at(dobj, pt)
    f["cond_dist_obj_px_at_end"] = at(dobj, cn[tl]) if cn[tl] is not None else None
    both = [t for t in vt if cn[t] is not None]
    f["n_both"] = len(both)
    f["same_frac"] = float(np.mean([np.linalg.norm(ct[t] - cn[t]) <= PASS_PX for t in both])) if both else None
    f["end_sep_px"] = float(np.linalg.norm(pt - cn[tl])) if cn[tl] is not None else None
    steps = [np.linalg.norm(ct[t] - ct[t - 1]) for t in vt[-8:] if t - 1 in vt]
    f["end_speed"] = float(np.mean(steps)) if steps else None
    yy, xx = np.mgrid[:H, :W]
    ext = []
    for t in range(len(fp)):
        c = ct[t] if ct[t] is not None else (ct[vt[-1]] if t > vt[-1] else start)
        cc = cn[t] if cn[t] is not None else c
        far = np.hypot(xx - c[0], yy - c[1]) > FAR
        farn = np.hypot(xx - cc[0], yy - cc[1]) > FAR
        ext.append(max(int((fp[t] & far).sum()) - int((fn[t] & farn).sum()), 0))
    f["chain_px"] = float(np.mean(ext[len(ext) // 3:]))
    if f["chain_px"] >= 150:
        cls = "chain"
    elif f["end_dist_obj_px"] <= STOP_PX and f["end_speed"] is not None and f["end_speed"] <= 1.5 and \
            (f["cond_dist_obj_px_at_end"] is None or f["cond_dist_obj_px_at_end"] >= 3 * STOP_PX):
        cls = "stop"
    elif f["same_frac"] is not None and f["same_frac"] >= 0.7:
        cls = "pass"
    else:
        cls = "deflect"
    f["cls"] = cls
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--nsh", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    files = sorted(a.dir.glob("pair_*.npz"))[a.shard::a.nsh]
    if a.max:
        files = files[: a.max]
    rows = []
    for fpath in files:
        try:
            ft = features(np.load(fpath))
        except Exception as e:  # noqa: BLE001
            ft = {"cls": "error", "err": str(e)}
        ft["pair"] = fpath.stem
        rows.append(ft)
        print(fpath.stem, ft["cls"], {k: round(v, 2) for k, v in ft.items() if isinstance(v, float)}, flush=True)
    a.out.write_text(json.dumps(rows, indent=0))
    from collections import Counter
    print("classes", Counter(r["cls"] for r in rows))


if __name__ == "__main__":
    main()
