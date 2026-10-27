"""Round 14: does an end-to-end editor react on real clips? Scores and labelled strips.

real:  for each condition dir (runs/e2e_real/<name>/<pair>.mp4, or the built-in "none" / "physics" renders), per clip
       R = pixels where the physics render differs from the none render after t_e (|diff| > 30, dilated, 480x272);
       rel = (d_none - d_phys) / (d_none + d_phys) of the video inside R (+1 = reacts like physics, -1 = no reaction).
       A condition's video is compared frame by frame on its own 24 fps timeline (49 frames for half speed).
kub:   for generated Kubric val pairs (runs/synth_traj/<name>/val/<pair>.npz), rel vs the ground truth as in
       eval_synth_consequence (region where target differs from the editor's input).
track: position-tolerant score (round 20, 2026-10-27; the pixel score above rewards blur: a sharp ball one diameter
       off scores below no reaction). Foreground = |frame - background| > 40 (opened), background = per-pixel median of
       the none and physics renders after t_e (the inserted object is static, so it is background). Per frame where
       physics and none differ, d(a, b) = symmetric mean nearest-foreground distance in px (480x272, capped at 80; 80
       if one side has foreground and the other none); rel = (D_none - D) / (D_none + D) with D = mean d(video, physics).
strip: labelled strips (rows = videos, columns = 5 times) for visual inspection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
from PIL import Image

ROOT = Path("/path/to/project")
W, H = 480, 272


def read_small(path, n=None):
    v = np.stack(list(iio.imiter(path)))
    if n is not None:
        v = v[:n]
    return np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in v]).astype(np.int16)


def region(a, b, t_e):
    r = (np.abs(a - b).max(-1) > 30).astype(np.uint8)
    r[:t_e] = 0
    return np.stack([cv2.dilate(f, np.ones((5, 5), np.uint8)) for f in r]).astype(bool)


def rel(video, pos, neg, r):
    if r.sum() < 50:
        return None
    d_pos = float(np.abs(video - pos)[r].mean())
    d_neg = float(np.abs(video - neg)[r].mean())
    return (d_neg - d_pos) / max(d_neg + d_pos, 1e-6)


def cmd_real(a):
    inputs = ROOT / a.inputs
    rows = []
    for name in a.names:
        for d in sorted(x for x in inputs.iterdir() if (x / "meta.json").exists()):
            t_e = json.loads((d / "meta.json").read_text())["t_e"]
            f = {"none": d / "none.mp4", "physics": d / "physics.mp4"}.get(name, ROOT / "runs/e2e_real" / name / f"{d.name}.mp4")
            if not f.exists():
                continue
            v = read_small(f)
            n = len(v)
            none, phys = read_small(d / "none.mp4", n), read_small(d / "physics.mp4", n)
            s = rel(v, phys, none, region(phys, none, t_e))
            if s is not None:
                rows.append({"cond": name, "pair": d.name, "rel": s})
        sel = [r["rel"] for r in rows if r["cond"] == name]
        if sel:
            print(f"{name:14s} clips {len(sel):2d}  mean rel {np.mean(sel):+.3f}  reacts (rel > 0) {sum(x > 0 for x in sel):2d}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "real_scores.json").write_text(json.dumps(rows, indent=0))


CAP = 80.0


def foreground(v, bg):
    fg = (np.abs(v - bg).max(-1) > 40).astype(np.uint8)
    return np.stack([cv2.morphologyEx(f, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) for f in fg]).astype(bool)


def chamfer(a, b):
    if not a.any() and not b.any():
        return 0.0
    if not a.any() or not b.any():
        return CAP
    da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 3)  # distance to the nearest a pixel
    db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)
    return min(0.5 * (float(db[a].mean()) + float(da[b].mean())), CAP)


def cmd_track(a):
    inputs = ROOT / a.inputs
    rows = []
    for name in a.names:
        for d in sorted(x for x in inputs.iterdir() if (x / "meta.json").exists()):
            t_e = json.loads((d / "meta.json").read_text())["t_e"]
            f = {"none": d / "none.mp4", "physics": d / "physics.mp4"}.get(name, ROOT / "runs/e2e_real" / name / f"{d.name}.mp4")
            if not f.exists():
                continue
            v = read_small(f)
            n = len(v)
            none, phys = read_small(d / "none.mp4", n), read_small(d / "physics.mp4", n)
            bg = np.median(np.concatenate([none[t_e:], phys[t_e:]]), axis=0)
            fv, fn, fp = foreground(v, bg), foreground(none, bg), foreground(phys, bg)
            frames = [t for t in range(t_e, n) if (np.abs(phys[t] - none[t]).max(-1) > 30).sum() >= 20]
            if not frames:
                continue
            D = np.mean([chamfer(fv[t], fp[t]) for t in frames])
            Dn = np.mean([chamfer(fn[t], fp[t]) for t in frames])
            rows.append({"cond": name, "pair": d.name, "rel": (Dn - D) / max(Dn + D, 1e-6), "D": D, "D_none": Dn})
        sel = [r["rel"] for r in rows if r["cond"] == name]
        if sel:
            dd = [r["D"] for r in rows if r["cond"] == name]
            print(f"{name:18s} clips {len(sel):2d}  track rel {np.mean(sel):+.3f}  reacts {sum(x > 0 for x in sel):2d}  D {np.mean(dd):5.1f} px", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "track_scores.json").write_text(json.dumps(rows, indent=0))


def cmd_kub(a):
    rows = []
    for name in a.names:
        for g in sorted((ROOT / "runs/synth_traj" / name / "val").glob("pair_*.npz")):
            z = np.load(ROOT / "data/pairs_kub/val" / g.name)
            meta = json.loads(bytes(z["meta"]).decode())
            if meta.get("insert_px", 0) < 200:
                continue
            t_e = int(z["t_e"])
            cond, tgt = z["cond"].astype(np.int16), z["target"].astype(np.int16)
            s = rel(np.load(g)["video"].astype(np.int16), tgt, cond, region(tgt, cond, t_e))
            if s is not None:
                rows.append({"cond": name, "pair": g.stem, "rel": s})
        sel = [r["rel"] for r in rows if r["cond"] == name]
        if sel:
            print(f"{name:14s} kubric val {len(sel):2d}  mean rel {np.mean(sel):+.3f}  win {np.mean([x > 0 for x in sel]):.2f}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "kub_scores.json").write_text(json.dumps(rows, indent=0))


def cmd_strip(a):
    a.out.mkdir(parents=True, exist_ok=True)
    for pid in a.pairs:
        if a.kind == "real":
            d = ROOT / a.inputs / pid
            t_e = json.loads((d / "meta.json").read_text())["t_e"]
            vids = [("source", d / "src.mp4"), ("none", d / "none.mp4"), ("physics", d / "physics.mp4")]
            vids += [(n, ROOT / "runs/e2e_real" / n / f"{pid}.mp4") for n in a.names]
            loaded = [(n, read_small(f).astype(np.uint8)) for n, f in vids if f.exists()]
        else:
            z = np.load(ROOT / "data/pairs_kub/val" / f"{pid}.npz")
            t_e = int(z["t_e"])
            loaded = [("source", z["source"]), ("input", z["cond"]), ("truth", z["target"])]
            loaded += [(n, np.load(ROOT / "runs/synth_traj" / n / "val" / f"{pid}.npz")["video"]) for n in a.names]
        rows = []
        for n, v in loaded:
            L = len(v)
            idx = [min(int(t_e + f * (L - 1 - t_e)), L - 1) for f in (0, 0.2, 0.4, 0.7, 1.0)]
            tiles = []
            for i in idx:
                tl = cv2.resize(np.ascontiguousarray(v[i]), (240, 136))
                cv2.putText(tl, f"{n} {i}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA)
                tiles.append(tl)
            rows.append(np.concatenate(tiles, 1))
        Image.fromarray(np.concatenate(rows, 0)).save(a.out / f"strip_{a.kind}_{pid}.jpg", quality=85)
        print("strip", pid, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("real", "track", "kub", "strip"))
    ap.add_argument("--names", nargs="+", default=[])
    ap.add_argument("--pairs", nargs="+", default=[])
    ap.add_argument("--kind", choices=("real", "kub"), default="real")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/diag_real")
    ap.add_argument("--inputs", default="runs/e2e_real_inputs", help="dir with src / none / physics per pair")
    a = ap.parse_args()
    {"real": cmd_real, "track": cmd_track, "kub": cmd_kub, "strip": cmd_strip}[a.cmd](a)


if __name__ == "__main__":
    main()
