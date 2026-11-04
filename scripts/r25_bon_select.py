"""Round 25g: automatic best-of-N selector for H3 f3 continuations (fixed before any seed 3-8 output was opened).
Per PIQ real19 pair: insert footprint = largest component of |none - src| > 30 at t_e (3x3 opening; as
r25_harmonize.region, not grown), resized to the generated 640x360. Per seed:
  D = max over frames >= t_e + 2 of the fraction of footprint pixels differing from generated frame t_e by > 40
      (the mover in front of / over the insert, or the insert redrawn); low = the insert is never crossed
  M = mean |frame-to-frame difference| outside the footprint over t_e .. t_e + 24, relative to the source over the
      same frames (the scene keeps moving; a frozen scene would otherwise win)
Pick argmin D among seeds with M >= 0.5 (all seeds if none). Known blind spot: a ball passing behind the insert keeps D low.
Usage (python with PyAV): r25_bon_select.py [--seeds 42,2,3,4,5,6,7,8]  -> runs/r25/bon_select.json"""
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


def motion(v, t0, t1, keep):
    d = np.abs(np.diff(v[t0:t1 + 1].astype(np.int16), axis=0)).max(-1)
    return float(d[:, keep].mean())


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
        src_s = small(src)
        t1 = min(t + 24, len(src_s) - 1)
        m_src = motion(src_s, t, t1, ~fp)
        row = {}
        for s in seeds:
            f = GEN / f"{p}__f3_s{s}.npz"
            if not f.exists():
                continue
            g = np.load(f)["gen"]
            dif = np.abs(g[t + 2:].astype(np.int16) - g[t].astype(np.int16)).max(-1) > 40
            D = float(dif[:, fp].mean(1).max())
            M = motion(g, t, min(t1, len(g) - 1), ~fp) / max(m_src, 1e-6)
            row[s] = {"D": round(D, 3), "M": round(M, 2)}
        ok = [s for s in row if row[s]["M"] >= 0.5] or list(row)
        pick = min(ok, key=lambda s: row[s]["D"]) if ok else None
        res[p] = {"seeds": row, "pick": pick, "footprint_px": int(fp.sum())}
        print(p.replace("piq_", ""), "pick", pick, " ".join(f"s{s}:D{v['D']:.2f}/M{v['M']:.1f}" for s, v in row.items()), flush=True)
    json.dump(res, open(R / "runs/r25/bon_select.json", "w"), indent=1)


if __name__ == "__main__":
    main()
