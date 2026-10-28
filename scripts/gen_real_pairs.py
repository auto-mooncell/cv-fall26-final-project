"""Round 20: counterfactual pseudo-pairs on REAL clips for end-to-end training (insertion).

For a training clip (scenario split below; the held-out scenarios are the end-to-end test set), sample random
interventions on the future path of a moving ball-like track, simulate with the round-18 reference physics (scene
geometry) and render with the round-18 compositor (same flags as runs/e2e_real_inputs_v3f). Each pair is written in
the Kubric pair format of src/train_vace_lora.py at 480x272, 12 fps, 49 frames:
  source  real frames,
  cond    the "none" render (intervention drawn, nothing reacts),
  target  the physics composite (real pixels moved along the simulated tracks),
  t_e, insert_mask, meta (json: clip, intervention, consequential, max deviation).
About 20% of pairs are kept although nothing reacts (the obstacle is missed): the editor must not invent reactions.
usage: CR_TRACKS=tracks_v3 CR_SCENE_DIR=runs/scene_geo_v3b CR_PARTS=1 CR_PLATE_FIRST=1 CR_GROW=41 CR_SCENE=1
       CR_DISOCC=1 CR_EFFECTS=1 CR_COVER3R=1 python scripts/gen_real_pairs.py OUT_DIR SHARD NSHARDS PER_CLIP SEED
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/path/to/project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import composite_real as CR  # noqa: E402
import eval_pcve_paste as E  # noqa: E402
import eval_real as ER  # noqa: E402
import oracle_sprites as O  # noqa: E402
import plausibility as PL  # noqa: E402
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402

# held-out scenarios (all views): the end-to-end test set uses their runs/e2e_real_inputs_v3f pairs
TEST_SCENARIOS = ("piq_ball_hits_duck", "piq_ball_train", "piq_roll_front_box", "piq_ball_ramp", "wc_carom_c")
EXCLUDE = ("domino", "piq_roll_in_box_left")  # out of plane / failed track (round 18)
OW, OH, T12 = 480, 272, 49
SLIDERS = ("car", "box", "block", "book", "mouse", "phone", "case", "brick")  # round 21: translate without rolling


def is_test(cid: str) -> bool:
    return cid.startswith(TEST_SCENARIOS)


def ball_like(d) -> bool:
    asp = []
    for t in np.nonzero(d["area"] > 0)[0][::3]:
        ys, xs = np.nonzero(d["mask"][t])
        if len(xs):
            asp.append((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))
    return bool(asp) and 0.6 <= float(np.median(asp)) <= 1.6


def sample_iv(rng, raw, movers, W, H, lab=None, t_min=0):
    """One random intervention: (iv dict, t_nat) or None."""
    m = movers[rng.integers(len(movers))]
    d = raw[m]
    ok = np.nonzero(d["area"] > 0)[0]
    uv = d["uv"].astype(np.float64).copy()
    uv[d["area"] <= 0] = np.nan
    uv = TR.fill(uv.astype(np.float32)).astype(np.float64)
    r = TR._radius(d["area"])
    sp = np.r_[0, np.linalg.norm(np.diff(uv, axis=0), axis=1)]
    cand = [t for t in ok if t >= max(ok[0] + 3, t_min) and sp[t] > 0.8]
    if not cand:
        return None
    t_nat = int(cand[rng.integers(max(1, len(cand) // 2))])  # early half of the motion: room for consequences
    dist = np.linalg.norm(uv - uv[t_nat], axis=1)
    reach = [t for t in range(t_nat + 1, ok[-1] + 1) if dist[t] >= rng.uniform(2.5, 6.0) * r]
    if not reach or reach[0] - t_nat > 45:
        return None
    k = reach[0]
    v = uv[min(k + 1, len(uv) - 1)] - uv[max(k - 1, 0)]
    if np.linalg.norm(v) < 1e-6:
        return None
    v = v / np.linalg.norm(v)
    nrm = np.array([-v[1], v[0]])
    kind = rng.choice(["box", "box", "ball", "plank", "stroke"])
    if kind == "box":
        w, h = rng.uniform(1.4, 3.0) * r, rng.uniform(1.4, 3.0) * r
        size, ext = {"w": round(w, 1), "h": round(h, 1)}, max(w, h) / 2
    elif kind == "ball":
        rr = rng.uniform(0.6, 1.4) * r
        size, ext = {"radius": round(rr, 1)}, rr
    elif kind == "plank":
        L = rng.uniform(3.0, 7.0) * r
        ang = float(np.degrees(np.arctan2(v[1], v[0])) + rng.uniform(30, 150))
        size, ext = {"length": round(L, 1), "thickness": round(max(0.35 * r, 8), 1), "angle_deg": round(ang, 1)}, 0.5 * max(0.35 * r, 8)
    else:  # stroke: a hand-drawn-looking polyline across the path
        L = rng.uniform(3.0, 7.0) * r
        base = np.array([np.cos(np.radians(rng.uniform(30, 150))), np.sin(np.radians(rng.uniform(30, 150)))])
        base = base[0] * nrm + base[1] * v
        npts = int(rng.integers(3, 6))
        s = np.linspace(-L / 2, L / 2, npts)
        jitter = rng.normal(0, 0.25 * r, npts)
        size = {"points": None, "width": round(max(0.35 * r, 8), 1)}
        ext = 0.5 * size["width"]
    off = rng.uniform(-0.9, 0.9) * (r + ext) if rng.random() < 0.8 else rng.choice([-1, 1]) * rng.uniform(1.3, 2.5) * (r + ext)
    c = uv[k] + off * nrm
    if kind == "stroke":
        pts = [(c + si * base + ji * np.array([-base[1], base[0]])).round(1).tolist() for si, ji in zip(s, jitter)]
        size["points"] = pts
    iv = {"type": str(kind), "position_xy": [round(float(c[0]), 1), round(float(c[1]), 1)], "size": size,
          "t_e": t_nat, "target_object": m, "auto": True}
    dl, _ = ER.discs_for(iv)
    for x, y, rd in dl:  # inside the frame, clear of every object at t_e
        if not (rd < x < W - rd and rd < y < H - rd):
            return None
        if lab is not None:  # on the support only: not on boxes, walls, ramps' blocks or off the table edge
            yy, xx = int(np.clip(y, 0, H - 1)), int(np.clip(x, 0, W - 1))
            win = lab[max(0, yy - int(rd)):yy + int(rd) + 1, max(0, xx - int(rd)):xx + int(rd) + 1]
            if lab[yy, xx] != 1 or (win == 2).mean() > 0.1 or (win == 3).mean() > 0.1:
                return None
        for n, o in raw.items():
            if o["area"][t_nat] > 0 and np.linalg.norm(o["uv"][t_nat] - [x, y]) < TR._radius(o["area"]) + rd + 4:
                return None
    return iv, t_nat


def main():
    out, shard, nsh, per_clip, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    out.mkdir(parents=True, exist_ok=True)
    trk_dir = os.environ.get("CR_TRACKS", "tracks_v3")
    scene_dir = ROOT / os.environ.get("CR_SCENE_DIR", "runs/scene_geo_v3b")
    m = json.loads((ER.REAL / "manifest.json").read_text())
    test = os.environ.get("CR_SPLIT", "train") == "test"  # round 20: held-out pseudo-pairs for evaluation (test scenarios only)
    clips = [c for c in (m["clips"] if isinstance(m, dict) else m)
             if is_test(c["id"]) == test and not any(e in c["id"] for e in EXCLUDE) and (ER.REAL / trk_dir / f"{c['id']}.npz").exists()]
    j0 = int(os.environ.get("CR_J0", "0"))  # name offset for a second batch into the same naming scheme
    min_cov = float(os.environ.get("CR_MIN_COV", "0"))  # round 20 E5: keep consequential pairs only if the zone covers them
    jobs = [(c, j) for c in clips for j in range(j0, j0 + per_clip)]
    jobs = jobs[shard::nsh]
    rng = np.random.default_rng(seed * 1000 + shard)
    cache = {}
    n_ok = 0
    for c, j in jobs:
        name = f"pair_{c['id']}_{j:04d}.npz"
        if (out / name).exists():
            continue
        if c["id"] not in cache:
            raw = TR.drop_parts(TR.dedupe(O.tracks(ER.REAL / trk_dir / f"{c['id']}.npz")))
            raw = {n: d for n, d in raw.items() if (d["area"] > 0).sum() >= 10}
            raw = dict(sorted(raw.items(), key=lambda kv: -(kv[1]["area"] > 0).sum())[:6])
            video = E.read(ER.REAL / c["clip"])
            z = np.load(scene_dir / f"{c['id']}.npz") if (scene_dir / f"{c['id']}.npz").exists() else None
            scene = {"lab": z["lab"], "comps": list(z["comps"])} if z is not None else None
            pt = "t_launch" in c  # round 21: Perception Test launch clips: the launched object after release, until the next action
            if pt:
                for d in raw.values():
                    d["area"][int(c["t_free"]) + 1:] = 0
            labels = {s_["name"]: s_["label"] for s_ in c.get("seeds", [])}
            movers = [n for n, d in raw.items() if np.ptp(d["uv"][d["area"] > 0], axis=0).max() > 4 * TR._radius(d["area"])
                      and (ball_like(d) or (pt and any(k in labels.get(n, "") for k in SLIDERS)))]
            if pt:
                movers = [n for n in movers if n == "moving_0"]
            cache = {c["id"]: (raw, video, scene, movers)}
        raw, video, scene, movers = cache[c["id"]]
        if not movers:
            continue
        H, W = video.shape[1:3]
        fps = float(c["fps"])
        first = min(int(np.argmax(d["area"] > 0)) for d in raw.values())
        for _attempt in range(80 if min_cov else 30):
            s = sample_iv(rng, raw, movers, W, H, None if scene is None else scene["lab"], int(c["t_launch"][1]) + 2 if "t_launch" in c else 0)
            if s is None:
                continue
            iv, t_nat = s
            if t_nat < first + 3:
                continue
            te24 = int(round(t_nat * 24 / fps))
            s0 = max(0, te24 - 8)
            idx = np.clip(np.round((s0 + np.arange(ER.T24)) * fps / 24).astype(int), 0, min(len(video) - 1, int(c.get("t_free", 10 ** 6))))
            t_e = te24 - s0
            inputs = {}
            for n, d in raw.items():
                uv = d["uv"].astype(np.float32).copy()
                uv[d["area"] <= 0] = np.nan
                inputs[n] = {"uv": uv[idx], "r": TR._radius(d["area"])}
            dl, static = ER.discs_for(iv)
            dl = dl[:: max(1, len(dl) // 8)][:8]
            cx, cy = np.mean([d_[0] for d_ in dl]), np.mean([d_[1] for d_ in dl])
            inputs[TR.INS] = {"uv": np.full((ER.T24, 2), np.nan, np.float32), "c": np.array([cx, cy], np.float32),
                              "r": float(max(d_[2] for d_ in dl)), "static": static, "discs": dl}
            none = {**{n: TR.fill(v["uv"]) for n, v in inputs.items() if n != TR.INS},
                    TR.INS: np.repeat(np.array([[cx, cy]], np.float32), ER.T24, 0)}
            phys = P.predict(inputs, t_e, ER.T24, scene=scene)
            dev = 0.0
            for n in raw:
                if n in phys:
                    a_, b_ = TR.fill(np.asarray(phys[n], np.float64)), none[n].astype(np.float64)
                    dd = np.linalg.norm(a_[t_e:] - b_[t_e:], axis=1)
                    dev = max(dev, float(np.nanmax(dd)) / max(TR._radius(raw[n]["area"]), 1.0))
            consequential = dev > 2.0
            if not consequential and rng.random() > 0.2:
                continue
            src = video[idx]
            cover = np.zeros(src.shape[:3], bool)
            big = np.zeros_like(cover)
            for n, d in raw.items():
                r_ = TR._radius(d["area"])
                vis_ = d["area"][idx] > 0
                moving = vis_.sum() >= 2 and np.ptp(d["uv"][idx][vis_], axis=0).max() >= 2 * r_
                for jj, t in enumerate(idx):
                    if d["area"][t] > 0:
                        big[jj] |= cv2.dilate(O.full(d["mask"][t], W, H).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
                        if moving:
                            cv2.circle(big[jj].view(np.uint8), (int(d["uv"][t][0]), int(d["uv"][t][1])), int(round(3 * r_)), 1, -1)
            cover = big.copy()
            for s_ in range(1, 3):
                cover[s_:] |= big[:-s_]
                cover[:-s_] |= big[s_:]
            plate = O.clean_plate(src, cover)
            CR.PERSP_YH = None
            v_none = CR.render(video, idx, raw, none, iv, static, t_e, plate, dl, TR.INS, ER.discs_for)
            v_phys = CR.render(video, idx, raw, phys, iv, static, t_e, plate, dl, TR.INS, ER.discs_for)
            sel = np.minimum(np.arange(T12) * 2, ER.T24 - 1)
            rs = lambda v: np.stack([cv2.resize(v[i], (OW, OH), interpolation=cv2.INTER_AREA) for i in sel])
            S_, C_, T_ = rs(src), rs(v_none), rs(v_phys)
            te12 = t_e // 2
            if consequential and min_cov:
                from zone import coverage, zone_mask
                cv_ = coverage(zone_mask(S_, C_, te12), C_, T_, te12)
                if cv_["changed_px"] >= 200 and cv_["coverage"] < min_cov:
                    continue
            ins = (np.abs(C_[te12].astype(np.int16) - S_[te12].astype(np.int16)).max(-1) > 20)
            meta = {"kind": "real_pseudo", "clip": c["id"], "iv": iv, "t_e24": int(t_e), "consequential": bool(consequential),
                    "max_dev_r": round(dev, 2), "fps_src": fps, "frames": T12, "fps": 12}
            tmp = out / ("tmp_" + name)  # not matched by the trainer's pair_*.npz glob while being written
            np.savez_compressed(tmp, source=S_, cond=C_, target=T_, t_e=np.int32(te12), insert_mask=ins,
                                meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
            os.replace(tmp, out / name)
            n_ok += 1
            print(name, iv["type"], "consequential" if consequential else "miss", round(dev, 1), flush=True)
            break
    print("shard", shard, "wrote", n_ok, flush=True)


if __name__ == "__main__":
    main()
