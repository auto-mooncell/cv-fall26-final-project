"""Round 21 feasibility: REVERSE insertion pairs from filmed collisions (the target is real footage).

For a real event where a mover M hits an object O that was at rest (O then moves away, so its start spot is filmed
uncovered), the pair is built backwards:
  source  the clip with O deleted: O erased from every frame (clean plate), M and anything O's absence affects
          re-simulated with the round-18 physics (op "delete") and composited with the round-18 compositor,
  cond    source with O's real pixels (frame t_e) pasted from t_e on (intervention drawn, nothing reacts),
  target  source before t_e, the filmed frames from t_e on (O "appears" at t_e and the filmed consequence follows).
The consequence the editor learns is filmed, not composited; the composite artefacts sit on the input side.
Same Kubric pair format as gen_real_pairs.py (480x272, 12 fps, 49 frames), plus meta.kind = "real_reverse".
usage: CR_TRACKS=tracks_v3 CR_SCENE_DIR=runs/scene_geo_v3b CR_PARTS=1 CR_PLATE_FIRST=1 CR_GROW=41 CR_SCENE=1
       CR_DISOCC=1 CR_EFFECTS=1 python scripts/gen_reverse_pairs.py OUT_DIR SHARD NSHARDS PER_EVENT SEED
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
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402
from gen_real_pairs import EXCLUDE, OH, OW, T12, is_test  # noqa: E402

CR.draw_insert = lambda *a, **k: None  # nothing is inserted on the source side: O is only deleted
FAR = -1.0e4
CLEAR = float(os.environ.get("CR_REV_CLEAR", "2.5"))  # O must leave its start spot by this many radii
VOID_PLATES = Path(os.environ["CR_VOID_PLATES"]) if os.environ.get("CR_VOID_PLATES") else None  # scripts/void_plates.py
WORN = {"bra", "sock", "socks", "glove", "gloves", "towel", "hat", "cap", "scarf", "belt", "tie"}  # slipped past SKIP


def no_contact_path(d, tc, fps):
    """M's centroid on all native frames: as filmed up to tc - 2k, then extrapolated with the velocity / acceleration
    fitted on [tc - 12k, tc - 2k] per axis (rolling friction, a fall); a decelerating mover stops instead of reversing."""
    k = max(1, int(round(fps / 24)))
    vis = d["area"] > 0
    uv = TR.fill(np.where(vis[:, None], d["uv"], np.nan).astype(np.float32)).astype(np.float64)
    path = uv.copy()
    t0 = tc - 2 * k
    ts = np.arange(max(tc - 12 * k, 1), t0 + 1)
    v = np.diff(uv, axis=0)[ts - 1]  # velocity at frame t = uv[t] - uv[t-1]
    A = np.c_[np.ones(len(ts)), ts - t0]
    coef = np.linalg.lstsq(A, v, rcond=None)[0] if len(ts) >= 3 else np.array([v.mean(0), np.zeros(2)])
    v0, a = coef[0], coef[1]
    vel, p = v0.copy(), uv[t0].copy()
    for t in range(t0 + 1, len(uv)):
        nv = vel + a
        if np.dot(nv, v0) <= 0:  # decelerated to rest
            nv = np.zeros(2)
            a = np.zeros(2)
        vel = nv
        p = p + vel
        path[t] = p
    return path


def find_events(raw, fps, t_min=0, movers=None):
    """[(t_contact, M, O)]: M moving into O, O at rest before the contact, O leaves its start spot afterwards.
    Contact = first frame (>= t_min, e.g. after the hand released M) with the gap between the two discs below
    0.35 (r_M + r_O); both must be tracked there (velocity-jump detection missed most real contacts)."""
    vis = {n: d["area"] > 0 for n, d in raw.items()}
    src = {n: P.smooth(TR.fill(np.where(vis[n][:, None], d["uv"], np.nan).astype(np.float32)).astype(np.float64))
           for n, d in raw.items()}
    radii = {n: max(TR._radius(d["area"]), 2.0) for n, d in raw.items()}
    k = max(1, int(round(fps / 24)))  # speeds per 24 fps frame
    sp = lambda n, a, b: float(np.nanmedian(np.linalg.norm(np.diff(src[n][max(a, 0):b], axis=0), axis=1))) * k if b - a > 1 else 0.0
    out = []
    for m in raw:
        if movers is not None and m not in movers:
            continue
        for o in raw:
            if o == m:
                continue
            both = vis[m] & vis[o]
            gap = np.linalg.norm(src[m] - src[o], axis=1) - radii[m] - radii[o]
            hit = [t for t in np.nonzero(both & (gap <= 0.35 * (radii[m] + radii[o])))[0] if t >= max(t_min, 6 * k)]
            if not hit:
                continue
            t = int(hit[0])
            if sp(o, t - 10 * k, t - k) > 0.5 or sp(m, t - 6 * k, t - k) < 1.5 or gap[max(t - 6 * k, 0)] < 0.5 * radii[m]:
                continue  # O must be resting, M arriving (not already touching it)
            later = np.nonzero(vis[o][t:])[0] + t
            o_disp = float(np.linalg.norm(src[o][later] - src[o][t - k], axis=1).max()) / radii[o] if len(later) else 0.0
            if o_disp < CLEAR:
                continue  # O never clears its start spot: the plate there would be inpainted, not filmed
            a_, b_ = t + 2 * k, t + 6 * k  # M must react (a 2D overlap can be M passing in front of / behind O)
            if b_ >= len(vis[m]) or not vis[m][a_:b_ + 1].all():
                continue
            v0, v1 = src[m][t - k] - src[m][t - 4 * k], src[m][b_] - src[m][a_]
            n0, n1 = np.linalg.norm(v0), np.linalg.norm(v1)
            turn = float(np.degrees(np.arccos(np.clip(np.dot(v0, v1) / max(n0 * n1, 1e-6), -1, 1)))) if n1 > 1e-3 else 180.0
            if not (o_disp >= 0.5 or turn > 30 or n1 / 4 < 0.5 * n0 / 3):
                continue
            others = [n for n in raw if n not in (m, o) and vis[n][t:].sum() > 1
                      and np.ptp(src[n][t:][vis[n][t:]], axis=0).max() > 0.5 * radii[n]]
            if others:  # a third object moves after the contact (a chain, or a hand): the no-contact source would
                continue  # keep that motion without its cause
            out.append((t, m, o))
    out.sort()
    firsts, seen = [], set()
    for t, m, o in out:  # first contact of each O only: later ones are already consequences
        if o not in seen:
            firsts.append((t, m, o))
            seen.add(o)
    return firsts


def main():
    out, shard, nsh, per_ev, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    out.mkdir(parents=True, exist_ok=True)
    trk_dir = os.environ.get("CR_TRACKS", "tracks_v3")
    scene_dir = ROOT / os.environ.get("CR_SCENE_DIR", "runs/scene_geo_v3b")
    m_ = json.loads((ER.REAL / "manifest.json").read_text())
    only = [s for s in os.environ.get("CR_CLIPS", "").split(",") if s]  # inspection only: may name held-out clips
    clips = [c for c in (m_["clips"] if isinstance(m_, dict) else m_)
             if (c["id"] in only if only else not is_test(c["id"])) and not any(e in c["id"] for e in EXCLUDE)
             and (ER.REAL / trk_dir / f"{c['id']}.npz").exists()]
    clips = clips[shard::nsh]
    rng = np.random.default_rng(seed * 1000 + shard)
    n_ok = 0
    for c in clips:
        raw = TR.drop_parts(TR.dedupe(O.tracks(ER.REAL / trk_dir / f"{c['id']}.npz")))
        raw = {n: d for n, d in raw.items() if (d["area"] > 0).sum() >= 10}
        raw = dict(sorted(raw.items(), key=lambda kv: -(kv[1]["area"] > 0).sum())[:6])
        fps = float(c["fps"])
        t_rel = int(c["t_launch"][1]) + 2 if "t_launch" in c else 0  # Perception Test: after the hand let go
        t_free = int(c.get("t_free", 10 ** 6))  # Perception Test: the person's next action starts after this frame
        for d in raw.values():  # nothing after it counts (a hand picking M up is not a consequence)
            d["area"][t_free + 1:] = 0
        evs = find_events(raw, fps, t_rel, ["moving_0"] if "t_launch" in c else None)  # the launched object only
        print(c["id"], "events", [(t, m, o) for t, m, o in evs], flush=True)
        if not evs:
            continue
        video = E.read(ER.REAL / c["clip"])
        H, W = video.shape[1:3]
        z = np.load(scene_dir / f"{c['id']}.npz") if (scene_dir / f"{c['id']}.npz").exists() else None
        scene = {"lab": z["lab"], "comps": list(z["comps"])} if z is not None else None
        labels = {s["name"]: s["label"].lower() for s in c.get("seeds", [])}
        for ei, (tc, mv, ob) in enumerate(evs):
            if labels.get(ob) in WORN:
                continue
            for j in range(per_ev):
                name = f"rev_{c['id']}_{ei:02d}_{j:02d}.npz"
                if (out / name).exists():
                    continue
                tc24 = int(round(tc * 24 / fps))
                lo24 = max(int(np.ceil(t_rel * 24 / fps)) + 1, tc24 - 20)  # O appears after the release and
                if lo24 > tc24 - 4:  # 0.17-0.85 s before the filmed contact
                    continue
                te24 = int(rng.integers(lo24, tc24 - 3))
                s0 = max(0, te24 - 8)
                idx = np.clip(np.round((s0 + np.arange(ER.T24)) * fps / 24).astype(int), 0, min(len(video) - 1, t_free))
                if tc > t_free - 12:  # under 0.4 s of filmed consequence before the hands return
                    continue
                t_e = te24 - s0
                if t_e < 2 or idx[t_e] < t_rel or raw[ob]["area"][idx[t_e]] <= 0 or raw[mv]["area"][idx[t_e]] <= 0:
                    continue
                gap = np.linalg.norm(raw[ob]["uv"][idx[t_e]] - raw[mv]["uv"][idx[t_e]]) - TR._radius(raw[ob]["area"]) - TR._radius(raw[mv]["area"])
                if gap < 4:
                    continue
                # round 21b: O pasted from frame t_e must already rest there (a hand placing O passed the 0.3 s check)
                kk = max(1, int(round(fps / 24)))
                seg = np.arange(idx[t_e], tc - kk + 1)
                ao = raw[ob]["area"][seg]
                if len(seg) and ((ao <= 0).any() or ao.max() / ao.min() > 1.4 or np.linalg.norm(
                        raw[ob]["uv"][seg] - raw[ob]["uv"][idx[t_e]], axis=1).max() > 0.3 * TR._radius(raw[ob]["area"])):
                    continue
                am = raw[mv]["area"][t_rel:tc][raw[mv]["area"][t_rel:tc] > 0]  # thrown at / away from the camera
                if len(am) < 3 or am.max() / am.min() > 2.0:
                    continue
                inputs = {}
                for n, d in raw.items():
                    uv = d["uv"].astype(np.float32).copy()
                    uv[d["area"] <= 0] = np.nan
                    inputs[n] = {"uv": uv[idx], "r": TR._radius(d["area"])}
                # every other object as filmed, O gone, M on its no-contact path (the round-18 physics replays only
                # the contacts it detects itself and left M bouncing off nothing in 6 of 24 first pairs)
                pred = {n: TR.fill(inputs[n]["uv"]) for n in raw if n not in (ob, mv)}
                pred[mv] = no_contact_path(raw[mv], tc, fps)[idx].astype(np.float32)
                pred[ob] = np.full((ER.T24, 2), FAR, np.float32)
                pred[TR.INS] = np.full((ER.T24, 2), FAR, np.float32)
                dev = {n: float(np.nanmax(np.linalg.norm(TR.fill(np.asarray(pred[n], np.float64)) - TR.fill(inputs[n]["uv"]).astype(np.float64), axis=1)))
                       / max(inputs[n]["r"], 1.0) for n in raw if n != ob}
                src = video[idx]
                big = np.zeros(src.shape[:3], bool)
                for n, d in raw.items():
                    r_ = TR._radius(d["area"])
                    for jj, t in enumerate(idx):
                        if d["area"][t] > 0:
                            big[jj] |= cv2.dilate(O.full(d["mask"][t], W, H).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
                            cv2.circle(big[jj].view(np.uint8), (int(d["uv"][t][0]), int(d["uv"][t][1])), int(round(2 * r_)), 1, -1)
                cover = big.copy()
                for s_ in range(1, 3):
                    cover[s_:] |= big[:-s_]
                    cover[:-s_] |= big[s_:]
                plate = O.clean_plate(src, cover)
                if VOID_PLATES:  # round 21b: under the resting O the plate is VOID's removal, not Telea's smear
                    vp = VOID_PLATES / f"{c['id']}__{ob}.npz"
                    if not vp.exists():
                        continue
                    zp = np.load(vp)
                    rep = cover.all(0) & cv2.dilate(zp["region"].astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
                    ring_ = cv2.dilate(rep.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool) & ~cover.all(0)
                    off = (plate[ring_].astype(np.float32).mean(0) - zp["plate"][ring_].astype(np.float32).mean(0)) if ring_.sum() > 50 else 0.0
                    a_ = np.maximum(cv2.GaussianBlur(rep.astype(np.float32), (0, 0), 4.0), rep.astype(np.float32))[..., None]
                    plate = (a_ * (zp["plate"].astype(np.float32) + off) + (1 - a_) * plate.astype(np.float32)).clip(0, 255).astype(np.uint8)
                CR.PERSP_YH = None
                dl = [(FAR, FAR, 1.0)]
                iv = {"type": "ball", "position_xy": [FAR, FAR], "size": {"radius": 1.0}}
                v_del = CR.render(video, idx, raw, pred, iv, True, 0, plate, dl, TR.INS, ER.discs_for)
                real = video[idx]
                a = CR.soft_mask(raw[ob]["mask"][idx[t_e]], W, H)[..., None]
                v_cond = v_del.copy()
                v_cond[t_e:] = (a * real[t_e].astype(np.float32) + (1 - a) * v_del[t_e:].astype(np.float32)).clip(0, 255).astype(np.uint8)
                v_tgt = v_del.copy()
                v_tgt[t_e:] = real[t_e:]
                sel = np.minimum(np.arange(T12) * 2, ER.T24 - 1)
                rs = lambda v: np.stack([cv2.resize(v[i], (OW, OH), interpolation=cv2.INTER_AREA) for i in sel])
                S_, C_, T_ = rs(v_del), rs(v_cond), rs(v_tgt)
                te12 = t_e // 2
                from zone import coverage, zone_mask
                cv_ = coverage(zone_mask(S_, C_, te12), C_, T_, te12)
                ins = (np.abs(C_[te12].astype(np.int16) - S_[te12].astype(np.int16)).max(-1) > 20)
                meta = {"kind": "real_reverse", "clip": c["id"], "mover": mv, "object": ob, "t_contact_src": tc, "t_e24": int(t_e),
                        "frozen_from24": int(np.argmax(idx >= t_free)) if (idx >= t_free).any() else None,
                        "consequential": True, "max_dev_r": {k: round(v, 2) for k, v in dev.items()}, "zone_cov": round(float(cv_["coverage"]), 3),
                        "fps_src": fps, "frames": T12, "fps": 12, "src_hw": [H, W]}
                tmp = out / ("tmp_" + name)
                np.savez_compressed(tmp, source=S_, cond=C_, target=T_, t_e=np.int32(te12), insert_mask=ins,
                                    meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
                os.replace(tmp, out / name)
                n_ok += 1
                print(name, mv, "->", ob, "dev", meta["max_dev_r"], "cov", meta["zone_cov"], flush=True)
    print("shard", shard, "wrote", n_ok, flush=True)


if __name__ == "__main__":
    main()
