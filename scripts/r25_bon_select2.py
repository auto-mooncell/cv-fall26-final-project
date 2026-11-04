"""Round 25g selector v2 (replaces v1 before any seed 3-8 output was opened: on the labelled seeds 42 / 2, v1's
insert-disturbance score D was LOW on the known pass-throughs (0.01-0.05: the ball passes behind the insert or the
insert is redrawn over it) and higher on the known bounces (0.2-0.4), i.e. inverted).
v2 follows the movers instead. Generated video at 640x360: background = per-pixel median over all frames; movers =
components (>= 150 px, 3x3 opening) of |frame - background| > 40 outside the insert footprint (dilated 9 px).
Approach side (v2.1) = the side of the insert the source mover nearest to it is on at t_e (v2 used the sign of the
largest source mover's motion, which picked the launched ball instead of the struck one in the train clips).
Per seed, over frames t_e + 1 .. end, with the insert's x-range [x0, x1] and centre row cy (+-80 px band):
  beyond = frames with a mover centroid past the far side (x > x1 + 8 for a rightward approach)  -> pass if >= 3
  reach  = some mover centroid within 30 px of the near side                                    -> it got there
  rev    = how far the mover nearest the insert moves back after its closest approach (px)
moved  = fraction of footprint pixels still changed over the last 8 frames (> 0.4: the insert was pushed away; v2.1)
Contact candidate = (reach and not pass) or moved. Pick = the candidate with the largest rev; if none, the seed with the
fewest beyond frames. Usage (python with PyAV): r25_bon_select2.py [--seeds 42,2,...]  -> runs/r25/bon_select2.json"""
import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy import ndimage

R = Path("/path/to/project")
INP, GEN = R / "runs/e2e_real_inputs_pf3", R / "runs/r25/h3real19"


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def small(v, W=640, H=360):
    return np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.BILINEAR)) for f in v])


def footprint(none_t, src_t):
    d = np.abs(none_t.astype(np.int16) - src_t.astype(np.int16)).max(-1) > 30
    d = ndimage.binary_opening(d, np.ones((3, 3)))
    lab, n = ndimage.label(d)
    m = lab == (int(np.argmax(ndimage.sum(d, lab, range(1, n + 1)))) + 1)
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((640, 360), Image.NEAREST)) > 127


def movers(v, excl, frames):
    bg = np.median(v[::2], axis=0)
    out = {}
    for f in frames:
        m = (np.abs(v[f].astype(np.int16) - bg.astype(np.int16)).max(-1) > 40) & ~excl
        m = ndimage.binary_opening(m, np.ones((3, 3)))
        lab, n = ndimage.label(m)
        if n == 0:
            out[f] = []
            continue
        sz = ndimage.sum(m, lab, range(1, n + 1))
        cs = ndimage.center_of_mass(m, lab, range(1, n + 1))
        out[f] = [(c[1], c[0], s) for c, s in zip(cs, sz) if s >= 150]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,2,3,4,5,6,7,8")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    res = {}
    for d in sorted(INP.iterdir()):
        p = d.name
        if not p.startswith("piq_"):
            continue
        t = int(json.load(open(d / "meta.json"))["t_e"])
        src, none = read(d / "src.mp4"), read(d / "none.mp4")
        fp = footprint(none[t], src[t])
        excl = ndimage.binary_dilation(fp, iterations=9)
        ys, xs = np.nonzero(fp)
        x0, x1, cy = xs.min(), xs.max(), ys.mean()
        sm = movers(small(src), excl, range(max(t - 6, 0), t + 1))
        sgn = 1
        for f in range(t, max(t - 7, -1), -1):  # the side the mover is on at t_e (v2.1: was its motion sign)
            band = [c for c in sm.get(f, []) if abs(c[1] - cy) < 80]
            if band:
                c = min(band, key=lambda c: abs(c[0] - (x0 + x1) / 2))
                sgn = 1 if c[0] < (x0 + x1) / 2 else -1
                break
        near, far = (x0, x1) if sgn > 0 else (x1, x0)
        row = {}
        for s in seeds:
            f = GEN / f"{p}__f3_s{s}.npz"
            if not f.exists():
                continue
            g = np.load(f)["gen"]
            mv = movers(g, excl, range(t + 1, len(g)))
            beyond, best, traj = 0, 1e9, []
            for k in sorted(mv):
                band = [c for c in mv[k] if abs(c[1] - cy) < 80]
                if any((c[0] - far) * sgn > 8 for c in band):
                    beyond += 1
                if band:
                    c = min(band, key=lambda c: abs(c[0] - near))
                    traj.append(c[0])
                    best = min(best, abs(c[0] - near))
            reach = best <= 30
            rev = 0.0
            if traj:
                tr = np.array(traj) * sgn
                i = int(np.argmax(tr))
                rev = float(tr[i] - tr[i:].min())
            moved = float((np.abs(g[-8:].astype(np.int16) - g[t].astype(np.int16)).max(-1) > 40)[:, fp].mean())
            row[s] = {"beyond": beyond, "reach": bool(reach), "near_px": round(float(best), 1), "rev": round(rev, 1),
                      "moved": round(moved, 2), "cand": bool((reach and beyond < 3) or moved > 0.4)}
        cands = [s for s in row if row[s]["cand"]]
        pick = (max(cands, key=lambda s: row[s]["rev"]) if cands else min(row, key=lambda s: row[s]["beyond"])) if row else None
        res[p] = {"seeds": row, "pick": pick, "dir": sgn, "insert_x": [int(x0), int(x1)]}
        print(p.replace("piq_", ""), "dir", sgn, "pick", pick, " ".join(
            f"s{s}:{'C' if v['cand'] else '-'} b{v['beyond']} n{v['near_px']:.0f} r{v['rev']:.0f} m{v['moved']:.2f}" for s, v in row.items()), flush=True)
    json.dump(res, open(R / "runs/r25/bon_select2.json", "w"), indent=1)


if __name__ == "__main__":
    main()
