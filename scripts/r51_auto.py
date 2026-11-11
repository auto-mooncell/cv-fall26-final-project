"""Round 51a automatic consequence score from the SAM 2.1 tracks (runs/r51/tracks) and the per-edit tests in
runs/r51/prompts.json. Positions are mapped into frame-11 coordinates (960x544) with each clip's own camera estimate
(r50_stab.camera; cached in runs/r51/cam/<set>/<id>__s<seed>.npy; identity for the fixed-camera round 49).
  cam SET..     compute the camera caches (cosmos25 + cv headless, CPU)
  calib         score the labelled S / L / O clips, fit the trajectory threshold, report agreement with the labels
  score SET..   apply the frozen rule to other sets (baselines) -> runs/r51/auto_<set>.json
Tests (frame k from 12 to 95; s = the key object's size, sqrt of its mask area at its first tracked frame):
  TRAJ     median |p_clip(k) - p_orig(k)| / s <= TAU (fit on the calibration set)
  NOTOUCH  TRAJ and no touch (key mask dilated by 0.15 s overlaps the added object's mask in no frame)
  CONTACT  touch in some frame
  STOP     touch, and after it the key never passes the added object (its centre stays on the approach side of the
           object's far edge) and the object moves <= 0.5 of its size: c; touch but passes or moves it: s; no touch: w
  ENTER    the key mask covers >= 20 % of itself inside the vacated box (mapped into frame k) in some frame
  STILL    the key (a domino beyond the gap / block) moves <= 0.5 s and keeps >= 50 % of its area"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

K0, K1 = 12, 96
ARMS = ("S", "L", "O")


def cam_path(st, i, s):
    return C.O / "cam" / st / f"{i}__s{s}.npy"


def load_cam(st, i, s, v):
    if v["round"] == "r49":
        return np.repeat(np.eye(3)[None], 96, 0)
    if st == "orig":
        return np.load(Path(v["rdir"]) / "edit" / v["item"] / "H.npy")
    return np.load(cam_path(st, i, s))


def cam(sets):
    import r50_stab as ST
    from PIL import Image
    for st in sets:
        for i, v in C.items().items():
            if v["round"] == "r49":
                continue
            for s in C.SEEDS:
                p = (Path(v["rdir"]) / f"h3_{st}" / f"{v['item']}__f3_s{s}.npz") if st in ARMS else C.O / st / f"{i}__s{s}.npz"
                dst = cam_path(st, i, s)
                if not p.exists() or dst.exists():
                    continue
                g = np.load(p)["gen"]
                g = np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BILINEAR)) for f in g])
                dst.parent.mkdir(parents=True, exist_ok=True)
                np.save(dst, ST.camera(g))
                print("cam", st, i, s, flush=True)


def to11(H, k, xy):
    if abs(np.linalg.det(H[k])) < 1e-6:          # failed camera estimate (never matched): position unknown
        return np.array([np.nan, np.nan])
    p = np.linalg.inv(H[k]) @ np.array([xy[0], xy[1], 1.0])
    return p[:2] / p[2]


def track(st, i, s):
    p = C.O / "tracks" / st / f"{i}__s{s}.npz"
    return np.load(p) if p.exists() else None


def pos11(t, name, H):
    uv = t[f"{name}__uv"] * 1.5                         # 640x360 -> 960x544
    out = np.full((96, 2), np.nan)
    for k in range(K0, K1):
        if np.isfinite(uv[k, 0]):
            out[k] = to11(H, k, uv[k])
    return out


def size(t, name):
    a = t[f"{name}__area"]
    nz = a[a > 0]
    return float(np.sqrt(nz[0]) * 1.5) if len(nz) else np.nan


def touch_frames(t, ks=0.15):
    import cv2
    km, am = C.unpack(t["key__mask"]), C.unpack(t["anchor__mask"])
    s = size(t, "key") / 1.5
    r = max(1, int(round(ks * s)))
    el = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return [k for k in range(K0, K1) if km[k].any() and am[k].any() and
            (cv2.dilate(km[k].astype(np.uint8), el) > 0)[am[k]].any()]


def clip_video(st, i, s, v):
    if st == "orig":
        from PIL import Image
        return np.stack([np.asarray(Image.fromarray(f).resize((640, 360), Image.BILINEAR)) for f in C.src(v)])
    p = (Path(v["rdir"]) / f"h3_{st}" / f"{v['item']}__f3_s{s}.npz") if st in ARMS else C.O / st / f"{i}__s{s}.npz"
    return np.load(p)["gen"] if p.exists() else None


def region_change(st, i, s, v, e):
    """REGION: mean |frame 95 - frame 11| (0-1) inside the vacated box, the box mapped into frame 95 by the clip's camera"""
    from PIL import Image
    g = clip_video(st, i, s, v)
    if g is None:
        return None
    H = load_cam(st, i, s, v)
    x0, y0, x1, y1 = e["vacated_box"]
    c = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], float).T
    q = H[95] @ c
    q = (q[:2] / q[2]) / 1.5
    a = np.clip([q[0].min(), q[1].min(), q[0].max(), q[1].max()], 0, [640, 360, 640, 360]).astype(int)
    b = (np.array([x0, y0, x1, y1]) / 1.5).astype(int)
    if a[2] - a[0] < 8 or a[3] - a[1] < 8:
        return 0.0
    r11 = np.asarray(Image.fromarray(g[11][b[1]:b[3], b[0]:b[2]]).resize((64, 64)), np.float32)
    r95 = np.asarray(Image.fromarray(g[95][a[1]:a[3], a[0]:a[2]]).resize((64, 64)), np.float32)
    return float(np.abs(r95 - r11).mean() / 255)


def features(st, i, s, v, e):
    if e["test"] == "REGION":
        r = region_change(st, i, s, v, e)
        return None if r is None else {"test": "REGION", "region": r}
    t, to = track(st, i, s), track("orig", i, 0)
    if t is None or to is None:
        return None
    H, Ho = load_cam(st, i, s, v), load_cam("orig", i, 0, v)
    f = {"test": e["test"]}
    pk, po = pos11(t, "key", H), pos11(to, "key", Ho)
    sk = size(to, "key")
    f["key_frames"] = int(np.isfinite(pk[:, 0]).sum())
    both = np.isfinite(pk[:, 0]) & np.isfinite(po[:, 0])
    f["traj"] = float(np.median(np.linalg.norm(pk[both] - po[both], axis=1)) / sk) if both.sum() >= 5 else np.inf
    # v2 (exploratory, declared after v1 failed its bar): where the key object ends up, mean of its last 12 tracked
    # positions in each clip; v1's median over all frames hid late events (the roll / book falls only after frame 60)
    ek, eo = np.where(np.isfinite(pk[:, 0]))[0][-12:], np.where(np.isfinite(po[:, 0]))[0][-12:]
    f["traj_end"] = (float(np.linalg.norm(pk[ek].mean(0) - po[eo].mean(0)) / sk) if len(ek) >= 3 and len(eo) >= 3
                     else np.inf)
    if "anchor__mask" in t.files:
        tf = touch_frames(t)
        f["touch"] = bool(tf)
        pa = pos11(t, "anchor", H)
        sa = size(t, "anchor")
        va = np.where(np.isfinite(pa[:, 0]))[0]
        f["anchor_moved"] = float(np.linalg.norm(pa[va[-1]] - pa[va[0]]) / sa) if len(va) >= 2 else 0.0
        if tf:
            k0 = tf[0]
            prev = [k for k in range(K0, k0) if np.isfinite(pk[k, 0])]
            ac = np.nanmean(pa[max(K0, k0 - 2):k0 + 3], 0) if np.isfinite(pa[:, 0]).any() else np.array(e["anchor_box"][:2])
            a = ac - pk[prev[-3] if len(prev) >= 3 else (prev[0] if prev else k0)]
            n = np.linalg.norm(a)
            a = a / n if n > 0 else np.array([1.0, 0.0])
            b = e["anchor_box"]
            half = 0.5 * abs(a[0]) * (b[2] - b[0]) + 0.5 * abs(a[1]) * (b[3] - b[1])
            after = [pk[k] for k in range(k0, K1) if np.isfinite(pk[k, 0])]
            f["passes"] = bool(any(float(np.dot(p - ac, a)) > half for p in after))
    if e["test"] == "ENTER":
        x0, y0, x1, y1 = e["vacated_box"]
        km = C.unpack(t["key__mask"])
        best = 0.0
        for k in range(K0, K1):
            if not km[k].any():
                continue
            c = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], float).T
            q = H[k] @ c
            q = (q[:2] / q[2]) / 1.5
            ys, xs = np.nonzero(km[k])
            inside = (xs >= q[0].min()) & (xs <= q[0].max()) & (ys >= q[1].min()) & (ys <= q[1].max())
            best = max(best, inside.mean())
        f["enter"] = best
    if e["test"] == "STILL":
        a = t["key__area"]
        v0 = np.where(a > 0)[0]
        f["still_area"] = float(a[K1 - 1] / a[v0[0]]) if len(v0) and a[v0[0]] > 0 else 0.0
        vk = np.where(np.isfinite(pk[:, 0]))[0]
        f["still_move"] = float(np.linalg.norm(pk[vk[-1]] - pk[vk[0]]) / sk) if len(vk) >= 2 else np.inf
    return f


VER = __import__("os").environ.get("R51_AUTO_VER", "v1")
SUF = "" if VER == "v1" else "_" + VER


def decide(f, tau, rho=0.08):
    t = f["test"]
    d = f["traj_end"] if VER == "v2" and "traj_end" in f else f.get("traj")
    if t == "REGION":
        return "c" if f["region"] >= rho else "w"
    if t == "TRAJ":
        return "c" if d <= tau else "w"
    if t == "NOTOUCH":
        return "c" if d <= tau and not f["touch"] and f["anchor_moved"] <= 0.5 else "w"
    if t == "CONTACT":
        return "c" if f["touch"] else "w"
    if t == "STOP":
        if not f["touch"]:
            return "w"
        return "s" if f.get("passes") or f["anchor_moved"] > 0.5 else "c"
    if t == "ENTER":
        return "c" if f["enter"] >= 0.2 else "w"
    if t == "STILL":
        return "c" if f["still_move"] <= 0.5 and f["still_area"] >= 0.5 else "w"


def labels():
    out = {}
    for rnd, d in C.ROUNDS.items():
        lab, key = json.load(open(d / "labels_clips.json")), json.load(open(d / "blind_key.json"))
        for it, sgl in lab.items():
            if it.startswith("_"):
                continue
            for j, ch in enumerate(sgl):
                a, s = key[it][chr(65 + j)].split("_s")
                out[(a, f"{rnd}_{it}", int(s))] = ch
    return out


def kappa(a, b):
    a, b = np.array(a), np.array(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def calib():
    pr, its, lab = json.load(open(C.O / "prompts.json")), C.items(), labels()
    feats = {}
    for (a, i, s), ch in lab.items():
        f = features(a, i, s, its[i], pr[i])
        if f is not None:
            feats[(a, i, s)] = (f, ch)
    print("scored", len(feats), "of", len(lab))
    best = None
    hum = [ch in "cs" for f, ch in feats.values()]
    for tau in np.arange(0.25, 4.01, 0.25):
        for rho in np.arange(0.02, 0.21, 0.02):
            auto = [decide(f, tau, rho) in "cs" for f, ch in feats.values()]
            acc = float(np.mean(np.array(auto) == np.array(hum)))
            if best is None or acc > best[2]:
                best = (float(tau), float(rho), acc)
    tau, rho = best[0], best[1]
    rows = {}
    for (a, i, s), (f, ch) in feats.items():
        rows[f"{a}|{i}|{s}"] = {"human": ch, "auto": decide(f, tau, rho),
                                **{k: (round(x, 3) if isinstance(x, float) else x) for k, x in f.items()}}
    hum_l = [r["human"] in "cs" for r in rows.values()]
    aut_l = [r["auto"] in "cs" for r in rows.values()]
    hum_s = [r["human"] == "c" for r in rows.values()]
    aut_s = [r["auto"] == "c" for r in rows.values()]
    rep = {"tau": tau, "rho": rho, "n": len(rows),
           "lenient_agree": float(np.mean(np.array(hum_l) == np.array(aut_l))), "lenient_kappa": kappa(hum_l, aut_l),
           "strict_agree": float(np.mean(np.array(hum_s) == np.array(aut_s))), "strict_kappa": kappa(hum_s, aut_s)}
    per = {}
    for k, r in rows.items():
        t = r["test"]
        per.setdefault(t, [0, 0])
        per[t][0] += (r["human"] in "cs") == (r["auto"] in "cs")
        per[t][1] += 1
    rep["per_test"] = per
    print(json.dumps(rep, indent=1))
    json.dump({"report": rep, "rows": rows}, open(C.O / f"auto_calib{SUF}.json", "w"), indent=1)


def score(sets):
    pr, its = json.load(open(C.O / "prompts.json")), C.items()
    rep = json.load(open(C.O / f"auto_calib{SUF}.json"))["report"]
    tau, rho = rep["tau"], rep["rho"]
    for st in sets:
        rows = {}
        for i, v in its.items():
            for s in C.SEEDS:
                f = features(st, i, s, v, pr[i])
                if f is not None:
                    rows[f"{i}|{s}"] = {"auto": decide(f, tau, rho), **{k: (round(x, 3) if isinstance(x, float) else x)
                                                                       for k, x in f.items()}}
        json.dump(rows, open(C.O / f"auto_{st}{SUF}.json", "w"), indent=1)
        n = sum(r["auto"] in "cs" for r in rows.values())
        print(st, "auto lenient correct", n, "of", len(rows), flush=True)


if __name__ == "__main__":
    {"cam": lambda: cam(sys.argv[2:]), "calib": calib, "score": lambda: score(sys.argv[2:])}[sys.argv[1]]()
