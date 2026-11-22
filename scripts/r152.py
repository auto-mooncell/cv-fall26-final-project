"""Round 152 (U1): on the 26 set-R null removals the source video is the ground truth after the edit (the removed object is
not involved). The mover is tracked in every method's seed-42 output with the round-128 tracker (SAM 2.1), prompted by the
box of the SOURCE mover track at frame 11 (no detector, no text), every video resized to 640 x 360 first. Error per frame
t >= t_e (8) = distance (px at 640 x 360) between the output's and the source track's mover centroids; frames where the
source has the mover and the output track is empty count as lost. Methods: SRC (the source re-tracked = tracker floor),
OURS (router v2 workflow), G (round 120: render every edit), MM, ROSE, VOID, EE, K. -> runs/r152/tracks/<m>_<it>.npz,
runs/r152/err.json. Usage (PCVE eval env, GPU): python r152.py track | score"""
import json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path("/path/to/project"); RUN = ROOT / "runs"; O = RUN / "r152"
W, H = 640, 360


def nulls():
    its = json.load(open(RUN / "r69/rm/items.json"))
    return sorted(i for i in its if not its[i].get("dropped") and its[i]["side"] == "null")


def v2(it):
    ct = json.load(open(RUN / "r128/contact_r69.json")); v1 = json.load(open(RUN / "r74/route_r69.json"))
    x = ct.get(it)
    return (x["d0.3"]["run"] >= 2) if x and x.get("key") else bool(v1[it]["hit"])


def files(it):
    S69 = RUN / "r69/rm"; man = json.load(open(RUN / "r120/manifest.json"))
    mm = S69 / "minimax" / f"r69_{it}__s42.npz"
    return {"SRC": S69 / "edit" / it / "src.npy", "OURS": (RUN / "r120/h3_Z" / f"{it}__f3_s42.npz") if v2(it) else mm,
            "G": Path(man["G"]["42"][it]), "MM": mm, "ROSE": RUN / "r120/rose" / f"r69_{it}__s42.npz",
            "VOID": RUN / "r125/void" / f"r69_{it}__s42.npz", "EE": S69 / "effecterase" / f"r69_{it}__s42.npz",
            "K": S69 / "kiwi" / f"r69_{it}__s42.npz"}


def unpack(m):
    return np.unpackbits(m, axis=1)[:, :W * H].reshape(len(m), H, W).astype(bool)


def load(p):
    import cv2
    a = np.load(p) if str(p).endswith(".npy") else np.load(p)["gen"]
    return np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in a])


def track():
    sys.path.insert(0, str(ROOT / "third_party/PCVE-RigidBench/eval"))
    import metrics.grounded_sam2_tracker as G
    (O / "tracks").mkdir(parents=True, exist_ok=True)
    tracker = G.GroundedSam2Tracker(sam2_ckpt=str(ROOT / "weights/sam2.1/sam2.1_hiera_large.pt"))
    for it in nulls():
        src_key = unpack(np.load(RUN / "r128/mover" / f"r69_{it}.npz")["key__mask"])
        ys, xs = np.nonzero(src_key[11])
        if not len(xs):
            continue
        b = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        for m, p in files(it).items():
            dst = O / "tracks" / f"{m}_{it}.npz"
            claim = Path(str(dst) + ".claim")
            if dst.exists() or not Path(p).exists():
                continue
            try:
                os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            video = load(p)
            orig = tracker._detect
            tracker._detect = lambda frame, text, _b=b: (np.array([_b]) if text == "key" else orig(frame, text))
            tr = tracker.track(video, {"key": {"text": "key", "anchor_frame": 11, "hint_uv": ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                                               "hint_radius_px": max(b[2] - b[0], b[3] - b[1]) / 2}})
            tracker._detect = orig
            np.savez_compressed(dst, **{f"key__{k}": tr["key"][k] for k in ("uv", "area", "mask") if k in tr["key"]})
            claim.unlink(missing_ok=True)
            print(it, m, int((tr["key"]["area"] > 0).sum()), flush=True)


def score():
    from math import comb
    T_E = 8
    per = {}
    for it in nulls():
        # amendment (before any reading of the numbers was used): the round-128 key__uv is in the source video's native
        # pixel frame, the masks (and our tracks) are 640 x 360; centroids are taken from the masks for both sides
        def cents(m):
            mk = unpack(m)
            out = np.full((len(mk), 2), np.nan); area = mk.sum((1, 2))
            for t in range(len(mk)):
                if area[t]:
                    ys, xs = np.nonzero(mk[t]); out[t] = (xs.mean(), ys.mean())
            return out, area
        su, sa = cents(np.load(RUN / "r128/mover" / f"r69_{it}.npz")["key__mask"])
        for m in files(it):
            f = O / "tracks" / f"{m}_{it}.npz"
            if not f.exists():
                continue
            ou, oa = cents(np.load(f)["key__mask"])
            T = min(len(su), len(ou))
            d, lost, n = [], 0, 0
            for t in range(T_E, T):
                if sa[t] <= 0:
                    continue
                n += 1
                if oa[t] <= 0:
                    lost += 1
                    continue
                d.append(float(np.hypot(*(np.asarray(ou[t], float) - np.asarray(su[t], float)))))
            per.setdefault(m, {})[it] = {"mean": float(np.mean(d)) if d else None, "lost": lost / max(n, 1), "n": n}
    summ = {}
    for m, d in per.items():
        e = [x["mean"] for x in d.values() if x["mean"] is not None]
        summ[m] = {"n": len(d), "mean_px": round(float(np.mean(e)), 2), "median_px": round(float(np.median(e)), 2),
                   "lost_frac": round(float(np.mean([x["lost"] for x in d.values()])), 3)}
    for X in per:
        if X == "OURS":
            continue
        ids = [i for i in per["OURS"] if i in per[X] and per["OURS"][i]["mean"] is not None and per[X][i]["mean"] is not None]
        b = sum(per["OURS"][i]["mean"] < per[X][i]["mean"] for i in ids); w = sum(per["OURS"][i]["mean"] > per[X][i]["mean"] for i in ids)
        summ[X]["ours_lower_vs_higher"] = (b, w, round(min(1, 2 * sum(comb(b + w, k) for k in range(max(b, w), b + w + 1)) / 2 ** (b + w)), 5) if b + w else 1)
    json.dump({"summary": summ, "per_edit": per}, open(O / "err.json", "w"), indent=1)
    for m, x in sorted(summ.items(), key=lambda kv: kv[1]["mean_px"]):
        print(m, x)


if __name__ == "__main__":
    {"track": track, "score": score}[sys.argv[1]]()
