"""Round 73 amendment (2026-11-16): the Z arm. Route = runs/r74/route_r73.json (r74_router.py r73, rule unchanged);
render items: the round-82 region (two-frame difference in the frame-11-stabilised clip with the item's homographies,
components >= 60 px, from t_e, united, + the removed object's box, dilated 25 px, warped back per frame; track fallback
when > 60 % of the frame) -> runs/r73/zones/<it>.npz, runs/r73/inputs_Z/<it> (links to inputs_L), runs/r73/route_Z.json.
Usage (cosmos25 + cv): python r73z.py zones"""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
O = R / "runs/r73"


def zones():
    import cv2
    from scipy import ndimage
    rt = {k: v for k, v in json.load(open(R / "runs/r74/route_r73.json")).items() if "route" in v}
    items = json.load(open(O / "items.json"))
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k41 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    (O / "zones").mkdir(exist_ok=True)
    (O / "inputs_Z").mkdir(exist_ok=True)
    out = {}
    for it, x in sorted(rt.items()):
        how = "render" if x["route"] == "L" else "minimax"
        out[it] = {"route": how, "side": items[it]["side"]}
        if how != "render":
            continue
        ed = O / "edit" / it
        src = np.load(ed / "src.npy")
        T, Hh, W = src.shape[:3]
        t_e = int(json.load(open(O / "inputs_L" / it / "meta.json"))["t_e"])
        H = np.load(ed / "H.npy") if (ed / "H.npy").exists() else np.repeat(np.eye(3)[None], T, 0)
        # 11-16: singular homographies (all-zero frames in the stored H) take the nearest valid frame (rule of r74_router)
        H = np.array(H, dtype=np.float64)
        bad = [k for k in range(len(H)) if not np.isfinite(H[k]).all() or abs(np.linalg.det(H[k])) < 1e-9]
        good = [k for k in range(len(H)) if k not in bad]
        for k in bad:
            H[k] = H[min(good, key=lambda j: abs(j - k))] if good else np.eye(3)
        warped, valid = [], []
        for k in range(T):
            Hi = np.linalg.inv(H[k])
            warped.append(cv2.warpPerspective(src[k], Hi, (W, Hh), flags=cv2.INTER_LINEAR))
            valid.append(cv2.warpPerspective(np.ones((Hh, W), np.uint8), Hi, (W, Hh), flags=cv2.INTER_NEAREST) > 0)
        warped, valid = np.stack(warped).astype(np.float32), np.stack(valid)
        U = np.zeros((Hh, W), bool)
        for k in range(max(t_e, 2), T):
            mv = (np.abs(warped[k] - warped[k - 2]).mean(-1) > 25) & valid[k] & valid[k - 2]
            lab, n = ndimage.label(mv)
            if n:
                sz = ndimage.sum(mv, lab, range(1, n + 1))
                U |= np.isin(lab, 1 + np.nonzero(sz >= 60)[0])
        E = np.zeros((Hh, W), bool)
        x0, y0, x1, y1 = items[it]["box"]
        E[y0:y1, x0:x1] = True

        def back(Zr):
            z = np.zeros((T, 360, 640), bool)
            for k in range(t_e, T):
                zk = cv2.warpPerspective(Zr, H[k], (W, Hh), flags=cv2.INTER_NEAREST)
                z[k] = cv2.resize(zk, (640, 360), interpolation=cv2.INTER_NEAREST) > 0
            return z
        z = back(cv2.dilate((U | E).astype(np.uint8), k25))
        how_z = "moving"
        if z[t_e:].mean() > 0.6:
            tz = np.load(O / "tracks" / "orig" / f"r73_{it}__s0.npz")
            Ut = np.zeros((Hh, W), bool)
            for nm in ("key", "removed"):
                if f"{nm}__mask" not in tz.files:
                    continue
                mk = np.unpackbits(tz[f"{nm}__mask"], axis=1)[:, :360 * 640].reshape(-1, 360, 640)
                for k in range(t_e, min(T, len(mk))):
                    m = cv2.resize(mk[k].astype(np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST)
                    Ut |= cv2.warpPerspective(m, np.linalg.inv(H[k]), (W, Hh), flags=cv2.INTER_NEAREST) > 0
            z = back(cv2.dilate((Ut | E).astype(np.uint8), k41))
            how_z = "tracks"
        np.savez_compressed(O / "zones" / f"{it}.npz", zone=np.packbits(z.reshape(-1)))
        out[it].update(t_e=t_e, zone_frac=round(float(z[t_e:].mean()), 3), zone_from=how_z)
        d = O / "inputs_Z" / it
        if not d.exists():
            os.symlink(os.path.realpath(O / "inputs_L" / it), d)
        print(it, out[it], flush=True)
    json.dump(out, open(O / "route_Z.json", "w"), indent=1)
    print("zones done", sum(v["route"] == "render" for v in out.values()), "render of", len(out), flush=True)


if __name__ == "__main__":
    {"zones": zones}[sys.argv[1]]()
