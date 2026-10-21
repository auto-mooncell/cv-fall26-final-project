"""End-to-end diagnosis directions 1-2 (no training): where does the editor prefer copying over the consequence?
Joins the per-pair preference of the probe (runs/diag_e2e/p2.json, runs/diag_e2e_v5_early/p2.json) with properties of
each synthetic pair (pairs_v3 val + held-out stroke): insertion kind, speed of the fastest object at the consequence
onset (px / frame at 12 fps), consequence onset delay after t_e (frames and latent frames; 4 frames per latent frame),
consequence size (pixels per frame and latent cells, from runs/diag_e2e/p1.json), effect magnitude (m).
Prints pref per stratum and Spearman correlations, for zero-shot (zone), v2 4k and v5 1k.
"""
import json
from pathlib import Path

import numpy as np

R = Path("/path/to/project")


def spearman(a, b):
    a, b = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(a, b)[0, 1])


def props():
    p1 = {(x["set"], x["pair"]): x for x in json.loads((R / "runs/diag_e2e/p1.json").read_text())}
    out = {}
    for sname, d in (("v3_val", "data/pairs_v3/val"), ("v3_stroke", "data/pairs_v3/test_stroke")):
        for f in sorted((R / d).glob("pair_*.npz"))[:24 if sname == "v3_val" else 16]:
            z = np.load(f, allow_pickle=True)
            cond, target, t_e = z["cond"].astype(np.int16), z["target"].astype(np.int16), int(z["t_e"])
            meta = json.loads(bytes(z["meta"]).decode())
            diff = (np.abs(target - cond).max(-1) > 30)
            per_frame = diff.reshape(len(diff), -1).sum(1)
            after = np.nonzero(per_frame[t_e:] > 20)[0]
            t_c = t_e + int(after[0]) if len(after) else None
            src = z["source"].astype(np.int16)
            mov = (np.abs(np.diff(src, axis=0)).max(-1) > 20).reshape(len(src) - 1, -1).sum(1)  # moving pixels per frame
            speed = None
            if t_c is not None:
                st = z["src_traj"]  # (T, n, 3) world positions
                v = np.linalg.norm(np.diff(st[:, :, :2], axis=0), axis=-1) * meta.get("fps", 12)  # m/s
                speed = float(v[max(t_c - 2, 0):t_c + 1].max())
            q = p1.get((sname, f.stem), {})
            out[(sname, f.stem)] = {"kind": meta["kind"], "t_e": t_e, "onset_delay": None if t_c is None else t_c - t_e,
                                    "speed_mps": speed, "effect_m": meta.get("effect_m"),
                                    "region_px": q.get("region_px_per_frame"), "latent_cells": q.get("latent_cells_per_frame")}
    return out


def main():
    P = props()
    rows = json.loads((R / "runs/diag_e2e/p2.json").read_text())
    f5 = R / "runs/diag_e2e_v5_early/p2.json"
    if f5.exists():
        rows += json.loads(f5.read_text())
    for model in ("zero_shot_zone", "v2_s4000", "v5_s1000"):
        sel = [r for r in rows if r["model"] == model and (r["set"], r["pair"]) in P]
        if not sel:
            continue
        print(f"== {model}: {len(sel)} synthetic pairs, mean pref {np.mean([r['pref'] for r in sel]):+.3f}")
        kinds = sorted({P[(r['set'], r['pair'])]['kind'] for r in sel})
        print("   by kind: " + ", ".join(f"{k} {np.mean([r['pref'] for r in sel if P[(r['set'], r['pair'])]['kind'] == k]):+.2f} "
                                         f"(n={sum(P[(r['set'], r['pair'])]['kind'] == k for r in sel)})" for k in kinds))
        for key, lab in (("speed_mps", "speed at onset (m/s)"), ("onset_delay", "onset delay (frames)"),
                         ("region_px", "consequence px/frame"), ("latent_cells", "latent cells/frame"), ("effect_m", "effect (m)")):
            xs = [(P[(r['set'], r['pair'])][key], r["pref"]) for r in sel if P[(r['set'], r['pair'])][key] is not None]
            if len(xs) < 6:
                continue
            x, y = np.array([a for a, _ in xs], float), np.array([b for _, b in xs], float)
            lo, hi = x <= np.median(x), x > np.median(x)
            print(f"   {lab:22s} rho {spearman(x, y):+.2f} | low half (<= {np.median(x):.2f}) pref {y[lo].mean():+.2f}, high half {y[hi].mean():+.2f}")
    d = [P[k]["onset_delay"] for k in P if P[k]["onset_delay"] is not None]
    print("onset delay after t_e (frames): median", np.median(d), "| in latent frames (4 frames each): median", np.median(d) / 4)


if __name__ == "__main__":
    main()
