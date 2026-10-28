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


def find_events(raw, fps):
    """[(t_contact, M, O)]: O at rest before the contact, M moving into it, O leaves its start spot afterwards."""
    src = {n: P.smooth(TR.fill(np.where((d["area"] > 0)[:, None], d["uv"], np.nan).astype(np.float32)).astype(np.float64))
           for n, d in raw.items()}
    radii = {n: max(TR._radius(d["area"]), 2.0) for n, d in raw.items()}
    ev = P.source_events(src, radii)
    k = max(1, int(round(fps / 24)))  # speeds per 24 fps frame
    out = []
    for o, evs in ev.items():
        if not evs:
            continue
        t, m = evs[0]  # first contact of O only: later ones are already consequences
        if t < 12 * k or m not in src:
            continue
        sp = lambda n, a, b: float(np.nanmedian(np.linalg.norm(np.diff(src[n][a:b], axis=0), axis=1))) * k
        if sp(o, t - 12 * k, t - 2 * k) > 0.3 or sp(m, t - 8 * k, t - 2 * k) < 1.0:
            continue
        if raw[o]["area"][t - 2 * k] <= 0 or raw[m]["area"][t - 2 * k] <= 0:
            continue
        vis = raw[o]["area"] > 0
        later = np.nonzero(vis[t:])[0] + t
        if not len(later) or np.linalg.norm(raw[o]["uv"][later] - raw[o]["uv"][t - 2 * k], axis=1).max() < CLEAR * radii[o]:
            continue  # O never clears its start spot: the plate there would be inpainted, not filmed
        out.append((int(t), m, o))
    return out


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
        evs = find_events(raw, fps)
        print(c["id"], "events", [(t, m, o) for t, m, o in evs], flush=True)
        if not evs:
            continue
        video = E.read(ER.REAL / c["clip"])
        H, W = video.shape[1:3]
        z = np.load(scene_dir / f"{c['id']}.npz") if (scene_dir / f"{c['id']}.npz").exists() else None
        scene = {"lab": z["lab"], "comps": list(z["comps"])} if z is not None else None
        for ei, (tc, mv, ob) in enumerate(evs):
            for j in range(per_ev):
                name = f"rev_{c['id']}_{ei:02d}_{j:02d}.npz"
                if (out / name).exists():
                    continue
                tc24 = int(round(tc * 24 / fps))
                te24 = tc24 - int(rng.integers(6, 21))  # O appears 0.25-0.85 s before the filmed contact
                s0 = max(0, te24 - 8)
                idx = np.clip(np.round((s0 + np.arange(ER.T24)) * fps / 24).astype(int), 0, len(video) - 1)
                t_e = te24 - s0
                if t_e < 2 or raw[ob]["area"][idx[t_e]] <= 0 or raw[mv]["area"][idx[t_e]] <= 0:
                    continue
                gap = np.linalg.norm(raw[ob]["uv"][idx[t_e]] - raw[mv]["uv"][idx[t_e]]) - TR._radius(raw[ob]["area"]) - TR._radius(raw[mv]["area"])
                if gap < 4:
                    continue
                inputs = {}
                for n, d in raw.items():
                    uv = d["uv"].astype(np.float32).copy()
                    uv[d["area"] <= 0] = np.nan
                    inputs[n] = {"uv": uv[idx], "r": TR._radius(d["area"])}
                inputs[TR.INS] = {"uv": np.full((ER.T24, 2), np.nan, np.float32), "c": np.zeros(2, np.float32), "r": 1.0,
                                  "static": True, "discs": [], "op": "delete", "target": ob}
                phys = P.predict(inputs, 0, ER.T24, scene=scene)
                pred = {n: phys[n] for n in raw if n != ob and n in phys}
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
