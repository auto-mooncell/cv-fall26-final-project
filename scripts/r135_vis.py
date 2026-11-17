"""Round 135 visibility filter for the human study (source-side only, no method output): object area at frame 11 as a
fraction of the frame, and (where a mover exists) the mover's largest centroid displacement from frame 11, as a fraction
of the frame width. -> runs/r135/vis.json"""
import json
from pathlib import Path
import numpy as np
R = Path("/path/to/project")
W, H = 640, 360


def unpack(m):
    return np.unpackbits(m, axis=1)[:, :W * H].reshape(len(m), H, W).astype(bool)


def disp(key):
    c = [(np.nonzero(f)[1].mean(), np.nonzero(f)[0].mean()) if f.any() else None for f in key]
    if c[11] is None:
        v = [x for x in c[:20] if x]
        if not v:
            return 0.0
        ref = v[-1]
    else:
        ref = c[11]
    d = [np.hypot(x[0] - ref[0], x[1] - ref[1]) for x in c[11:] if x]
    return float(max(d) / W) if d else 0.0


out = {}
# set R (removals, fixed camera) and round 73 (removals, moving camera)
for st, base, tr in (("r69", "runs/r69/rm", "runs/r69/rm/tracks/orig/r69_{}__s0.npz"), ("r73", "runs/r73", "runs/r73/tracks/orig/r73_{}__s0.npz")):
    its = {k: v for k, v in json.load(open(R / base / "items.json")).items() if not v.get("dropped")}
    for it, v in its.items():
        rem = unpack(np.load(R / tr.format(it))["removed__mask"])
        mz = np.load(R / f"runs/r128/mover/{st}_{it}.npz")
        dd = disp(unpack(mz["key__mask"])) if "key__mask" in mz.files else None
        out[f"{st}/{it}"] = {"area": round(float(rem[11].mean()), 4), "disp": None if dd is None else round(dd, 3), "side": v["side"]}
# round 131 (consequential additions): added box area; mover = round-128 track of the source item
it131 = json.load(open(R / "runs/r131/items.json"))
for it, v in it131.items():
    x0, y0, x1, y1 = v["box"]
    mz = np.load(R / f"runs/r128/mover/r69_{v['from']}.npz")
    out[f"r131/{it}"] = {"area": round((x1 - x0) * (y1 - y0) / (960 * 544), 4), "disp": round(disp(unpack(mz["key__mask"])), 3), "side": "on"}
# moving-camera additions (rounds 58f / 69): pasted object area = |C - src| > 12 at mid frame
for st, base in (("r58f", "runs/r58f"), ("r69a", "runs/r69/add")):
    for it in json.load(open(R / base / "items.json")):
        s = np.load(R / base / "src" / f"{it}.npy"); c = np.load(R / base / "C" / f"{it}.npz")["gen"]
        k = len(s) // 2
        a = float((np.abs(c[k].astype(np.int16) - s[k].astype(np.int16)).max(-1) > 12).mean())
        out[f"{st}/{it}"] = {"area": round(a, 4), "disp": None, "side": "add"}
(R / "runs/r135").mkdir(exist_ok=True)
json.dump(out, open(R / "runs/r135/vis.json", "w"), indent=0)
for g in ("r69", "r73", "r131", "r58f", "r69a"):
    rows = [v for k, v in out.items() if k.startswith(g + "/")]
    ok = [v for v in rows if v["area"] >= 0.01 and (v["disp"] is None or v["disp"] >= 0.15)]
    print(g, "n", len(rows), "pass", len(ok), "by side", {s: sum(1 for v in ok if v["side"] == s) for s in set(v["side"] for v in rows)},
          "area med", round(float(np.median([v["area"] for v in rows])), 4))
