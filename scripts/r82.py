"""Round 82: the current workflow on the round-67 comparison clips (rounds 49 / 50 / 50b, 27 edits). Round 67b compared
the round-49 L renders (free H3 render after a pinned prefix: objects swelled, chains over-ran) with Bernini / ROSE.
Since then the workflow pins everything outside an edit region and routes edits that need no consequence to a copy.
  route:  removals -> round-74 track router (runs/r74/route_r51.json): MM -> the MiniMax-Remover clip (round 57, same
          seed), L -> region render; inserts -> round-47 contact module (runs/<r>/contact.json): no contact -> the INPUT
          (none, the edit with the original motion), contact -> region render.
  region: per clip, in frame-11 coordinates (camera removed with the round-50 similarity homographies H[k]: 11 -> k;
          identity for round 49): moving pixels |warped frame k - warped frame k-2| > 25 (mean RGB), components
          >= 60 px, from the edit frame t_e on, united over frames, plus the edited object's area (removal: items box;
          insert: |none - src| > 30 at frame 11), dilated 25 px; warped back to each frame k >= t_e; frames < t_e empty.
  render: the round-49/50/50b L inputs unchanged (same prompt with the layer's text, same none.mp4, f3 feeding) with
          --zone: tokens outside the region pinned to none.mp4. Seeds 42 / 2 / 3 (removals), 42 (inserts).
  zones (CPU) -> runs/r82/zones_<r>/<item>.npz, runs/r82/inputs_<r>{,_rm}/<item> (links), runs/r82/route.json
  assemble (CPU) -> runs/r82/Z/<r>_<item>__s<seed>.npz (the routed output, gen 96 x 360 x 640 like the baselines)"""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
O = R / "runs/r82"
ROUNDS = ("r49", "r50", "r50b")


def zones():
    import cv2
    from scipy import ndimage
    route74 = json.load(open(R / "runs/r74/route_r51.json"))
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    route = {}
    for r in ROUNDS:
        items = json.load(open(R / "runs" / r / "items.json"))
        contact = json.load(open(R / "runs" / r / "contact.json"))
        (O / f"zones_{r}").mkdir(parents=True, exist_ok=True)
        for it, v in items.items():
            key = f"{r}_{it}"
            if v["kind"] == "remove":
                how = "render" if route74[key]["route"] == "L" else "minimax"
            else:
                how = "render" if contact[it]["contact"] else "input"
            route[key] = {"kind": v["kind"], "side": v["side"], "route": how}
            if how != "render":
                continue
            ed = R / "runs" / r / "edit" / it
            src = np.load(ed / "src.npy")
            T, Hh, W = src.shape[:3]
            meta = json.load(open(R / "runs" / r / "inputs_L" / it / "meta.json"))
            t_e = int(meta["t_e"])
            H = np.load(ed / "H.npy") if (ed / "H.npy").exists() else np.repeat(np.eye(3)[None], T, 0)
            warped, valid = [], []
            for k in range(T):
                Hi = np.linalg.inv(H[k])
                warped.append(cv2.warpPerspective(src[k], Hi, (W, Hh), flags=cv2.INTER_LINEAR))
                valid.append(cv2.warpPerspective(np.ones((Hh, W), np.uint8), Hi, (W, Hh), flags=cv2.INTER_NEAREST) > 0)
            warped, valid = np.stack(warped).astype(np.float32), np.stack(valid)
            U = np.zeros((Hh, W), bool)
            for k in range(max(t_e, 2), T):
                # pilot amendment (before any render): two-frame difference in the stabilised frame, not the difference
                # to the clip median (exposure drift and handheld parallax marked whole frames as moving)
                mv = (np.abs(warped[k] - warped[k - 2]).mean(-1) > 25) & valid[k] & valid[k - 2]
                lab, n = ndimage.label(mv)
                if n:
                    sz = ndimage.sum(mv, lab, range(1, n + 1))
                    U |= np.isin(lab, 1 + np.nonzero(sz >= 60)[0])
            E = np.zeros((Hh, W), bool)
            if v["kind"] == "remove":
                x0, y0, x1, y1 = v["box"]
                E[y0:y1, x0:x1] = True
            else:
                none = np.load(ed / "none.npy", mmap_mode="r")
                E = np.abs(none[11].astype(np.float32) - src[11].astype(np.float32)).mean(-1) > 30
                E = cv2.morphologyEx(E.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            def back(Zr):
                z = np.zeros((T, 360, 640), bool)
                for k in range(t_e, T):
                    zk = cv2.warpPerspective(Zr, H[k], (W, Hh), flags=cv2.INTER_NEAREST)
                    z[k] = cv2.resize(zk, (640, 360), interpolation=cv2.INTER_NEAREST) > 0
                return z
            z = back(cv2.dilate((U | E).astype(np.uint8), k25))
            how_z = "moving"
            if z[t_e:].mean() > 0.6:
                # pilot amendment 2 (before any render): where frame differencing marks most of the frame (shake,
                # parallax), the region is the round-51 SAM 2.1 tracks of the mover (key) and the removed object, united
                # over frames in frame-11 coordinates, plus the edited area, dilated 41 px
                tz = np.load(R / f"runs/r51/tracks/orig/{key}__s0.npz")
                Ut = np.zeros((Hh, W), bool)
                for nm in ("key", "removed"):
                    if f"{nm}__mask" not in tz.files:
                        continue
                    mk = np.unpackbits(tz[f"{nm}__mask"], axis=1)[:, :360 * 640].reshape(-1, 360, 640)
                    for k in range(t_e, min(T, len(mk))):
                        m = cv2.resize(mk[k].astype(np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST)
                        Ut |= cv2.warpPerspective(m, np.linalg.inv(H[k]), (W, Hh), flags=cv2.INTER_NEAREST) > 0
                k41 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
                z = back(cv2.dilate((Ut | E).astype(np.uint8), k41))
                how_z = "tracks"
            np.savez_compressed(O / f"zones_{r}" / f"{it}.npz", zone=np.packbits(z.reshape(-1)))
            route[key]["zone_frac"] = round(float(z[t_e:].mean()), 3)
            route[key]["zone_from"] = how_z
            for d in [O / f"inputs_{r}"] + ([O / f"inputs_{r}_rm"] if v["kind"] == "remove" else []):
                d.mkdir(parents=True, exist_ok=True)
                if not (d / it).exists():
                    os.symlink(os.path.realpath(R / "runs" / r / "inputs_L" / it), d / it)
            print(key, route[key], flush=True)
    json.dump(route, open(O / "route.json", "w"), indent=1)
    print({h: sum(1 for x in route.values() if x["route"] == h) for h in ("render", "minimax", "input")}, flush=True)


def assemble():
    """the routed output per clip and seed, in the baselines' format (r51_common.save: gen + native_frames)"""
    sys.path.insert(0, str(R / "scripts"))
    import r51_common as C
    route = json.load(open(O / "route.json"))
    its = C.items()
    (O / "Z").mkdir(parents=True, exist_ok=True)
    for key, x in route.items():
        v = its[key]
        r, it = key.split("_", 1)
        for s in ((42, 2, 3) if x["kind"] == "remove" else (42,)):
            dst = O / "Z" / f"{key}__s{s}.npz"
            if dst.exists():
                continue
            if x["route"] == "render":
                p = O / f"h3_{r}" / f"{it}__f3_s{s}.npz"
                if not p.exists():
                    print("missing", p, flush=True)
                    continue
                g = np.load(p)["gen"]
            elif x["route"] == "minimax":
                g = np.load(C.O / "minimax" / f"{key}__s{s}.npz")["gen"]
            else:
                g = np.load(C.O / "copy" / f"{key}__s{s}.npz")["gen"]
            C.save(dst, g, len(g))
    print("assembled", len(list((O / "Z").glob("*.npz"))), flush=True)


if __name__ == "__main__":
    {"zones": zones, "assemble": assemble}[sys.argv[1]]()
