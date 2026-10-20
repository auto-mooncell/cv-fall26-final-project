"""What exactly is wrong with the learned model at contact? (2026-10-20, after the r4gt partial review: learned never
chosen best, raters report penetration). No training; D4 seed 0 vs GT (and physics2d) on objects whose GT motion is
changed by a STATIC obstacle, excluding objects ejected at insertion (moved > 0.5 r within 2 frames of t_e).

Per object, with t_c = first frame after t_e + 2 where |GT - source| > 0.3 r (the GT reaction onset):
  onset lag      first frame |pred - source| > 0.3 r, minus t_c (negative = reacts early, inf = never),
  speed ratio    |v_pred| / |v_gt| over [t_c + 2, t_c + 8] (v = mean frame displacement),
  angle          between v_pred and v_gt on that window (deg),
  depth          min over t >= t_e of dist(centre, nearest disc) / (r + rd), pred minus GT (negative = deeper),
  end error      |pred - GT| at the last frame, in r.
Sets: TRK dev + test (tracker inputs, exact GT labels) and synthetic val_static (exact inputs, sim GT).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "src"))
sys.path.insert(0, str(R / "scripts"))
import eval_trk as ET  # noqa: E402
import track_model as M  # noqa: E402
import track_physics2d as P  # noqa: E402
from tracks import INS, fill  # noqa: E402


def first(mask, start):
    idx = np.nonzero(mask[start:])[0]
    return start + int(idx[0]) if len(idx) else None


def per_object(src, gt, pred, r, discs, t_e):
    T = len(gt)
    r = max(float(r), 2.0)
    if np.isnan(gt[min(t_e + 2, T - 1)]).any() or np.linalg.norm(gt[min(t_e + 2, T - 1)] - src[min(t_e + 2, T - 1)]) > 0.5 * r:
        return None  # ejected at insertion (or missing)
    dg = np.linalg.norm(gt - src, axis=-1)
    t_c = first(dg > 0.3 * r, t_e + 2)
    if t_c is None or t_c + 8 >= T:
        return None
    dp = np.linalg.norm(pred - src, axis=-1)
    t_p = first(dp > 0.3 * r, t_e)
    a, b = t_c + 2, t_c + 8
    vg = (gt[b] - gt[a]) / (b - a)
    vp = (pred[b] - pred[a]) / (b - a)
    if np.linalg.norm(vg) < 0.05 * r:
        return None
    cos = float(np.dot(vg, vp) / (np.linalg.norm(vg) * np.linalg.norm(vp) + 1e-9))
    d = np.array(discs)

    def depth(tr):
        q = [min(np.linalg.norm(tr[t] - d[:, :2], axis=-1) / (r + d[:, 2])) for t in range(t_e, T) if not np.isnan(tr[t]).any()]
        return min(q) if q else np.nan

    clear = depth(src)  # how squarely the source path runs into the obstacle (< 1 = centre path enters r + rd)
    return {"clear": clear, "lag": (t_p - t_c) if t_p is not None else np.inf, "speed": float(np.linalg.norm(vp) / np.linalg.norm(vg)),
            "angle": float(np.degrees(np.arccos(np.clip(cos, -1, 1)))), "depth": depth(pred) - depth(gt),
            "end": float(np.linalg.norm(pred[-1] - gt[-1]) / r)}


def summarise(name, rows):
    if not rows:
        print(name, "no objects"); return
    lag = np.array([x["lag"] for x in rows])
    fin = np.isfinite(lag)
    sp = np.array([x["speed"] for x in rows]); an = np.array([x["angle"] for x in rows])
    dp = np.array([x["depth"] for x in rows]); en = np.array([x["end"] for x in rows])
    print(f"{name:28s} n={len(rows):4d} | never reacts {1 - fin.mean():.2f} | onset lag median {np.nanmedian(lag[fin]) if fin.any() else np.nan:+.1f} fr "
          f"(early >2fr {np.mean(lag[fin] < -2) if fin.any() else 0:.2f}, late >2fr {np.mean(lag[fin] > 2) if fin.any() else 0:.2f}) | "
          f"speed ratio median {np.nanmedian(sp):.2f} (<0.5: {np.mean(sp < 0.5):.2f}) | angle median {np.nanmedian(an):.0f} deg (>45: {np.mean(an > 45):.2f}) | "
          f"deeper than GT {np.mean(dp < -0.1):.2f} (median {np.nanmedian(dp):+.2f}) | end err median {np.nanmedian(en):.2f} r")
    cl = np.array([x["clear"] for x in rows])
    for lo, hi in ((0, 0.5), (0.5, 0.8), (0.8, 1.0), (1.0, 9)):
        sel = (cl >= lo) & (cl < hi)
        if sel.any():
            print(f"    source clearance {lo}-{hi}: n={sel.sum():4d} never reacts {1 - fin[sel].mean():.2f}  speed<0.5 {np.mean(sp[sel] < 0.5):.2f}  deeper {np.mean(dp[sel] < -0.1):.2f}")


def main():
    """Usage: diag_learned.py [--syn DIR] [--exclude-ejected] NAME=CKPT ...  (default: D4 seed 0 on tracks_v2/val_static)."""
    args = sys.argv[1:]
    syn_dir = R / "data/tracks_v2/val_static"
    if "--syn" in args:
        syn_dir = Path(args[args.index("--syn") + 1]); del args[args.index("--syn"):args.index("--syn") + 2]
    excl = "--exclude-ejected" in args
    args = [x for x in args if x != "--exclude-ejected"]
    nets = {x.split("=", 1)[0]: M.load(Path(x.split("=", 1)[1])) for x in args} or {"learned": M.load(R / "runs/track_model/d4_static/model.pt")}
    names = list(nets) + ["physics2d"]
    rows = {n: [] for n in names}
    for split in ("dev", "test"):
        for d in sorted((R / "data/trk_render" / split).glob("case_*")):
            if not (d / "target_tracks.npz").exists():
                continue
            if excl and ET.ejected(d):
                continue
            c_trk, c_gt, meta = ET.load_case(d)
            ins = c_trk["inputs"][INS]
            if ins.get("op") or not ins.get("static") or len(c_trk["inputs"]) < 2:
                continue
            t_e, T = c_trk["t_e"], c_trk["T"]
            g = np.load(d / "gt.npz")
            preds = {n: M.predict(net, c_trk["inputs"], t_e, T, 1280, 720) for n, net in nets.items()}
            preds["physics2d"] = P.predict(c_trk["inputs"], t_e, T)
            for k, v in c_trk["inputs"].items():
                if k == INS:
                    continue
                i = int(k[3:])
                for name, p in preds.items():
                    x = per_object(g["src_uv"][i], g["tgt_uv"][i], fill(np.asarray(p[k], np.float64)), g["r_px"][i], ins["discs"], t_e)
                    if x:
                        rows[name].append(x)
    for name, x in rows.items():
        summarise(f"TRK dev+test {name}", x)
    z = np.load(sorted(syn_dir.glob("shard_*.npz"))[0])
    syn = {n: [] for n in names}
    for s in range(min(1500, len(z["t_e"]))):
        if not z["static"][s]:
            continue
        t_e = int(z["t_e"][s])
        ok = np.nonzero(z["obj_mask"][s])[0]
        inputs = {f"obj{i}": {"uv": z["src_uv"][s, i].copy(), "r": float(z["r_px"][s, i])} for i in ok}
        discs = [tuple(map(float, q)) for q, m in zip(z["discs"][s], z["disc_mask"][s]) if m]
        c = np.mean(np.array(discs)[:, :2], 0).astype(np.float32)
        inputs[INS] = {"uv": np.full((96, 2), np.nan, np.float32), "c": c, "r": max(q[2] for q in discs), "static": True, "discs": discs}
        preds = {n: M.predict(net, inputs, t_e, 96, 1280, 720) for n, net in nets.items()}
        preds["physics2d"] = P.predict(inputs, t_e, 96)
        for i in ok:
            for name, p in preds.items():
                x = per_object(z["src_uv"][s, i], z["tgt_uv"][s, i], fill(np.asarray(p[f"obj{i}"], np.float64)), z["r_px"][s, i], discs, t_e)
                if x:
                    syn[name].append(x)
    for name, x in syn.items():
        summarise(f"synthetic {syn_dir.name} {name}", x)


if __name__ == "__main__":
    main()
