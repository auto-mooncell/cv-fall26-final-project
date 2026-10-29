"""Round 22 audit of pair outcomes from the SIMULATED target tracks. Each real_pseudo pair stores its intervention (meta.iv,
t_nat = iv.t_e at the source fps) and clip; the target was rendered along track_physics2d.predict on the clip's tracks
(scripts/gen_real_pairs.py). This script rebuilds the same inputs, re-runs predict and classifies the mover's simulated
track against the 'none' track: chain (another tracked object deviates > 1 radius), stop (mover ends at rest next to the
obstacle while the none mover is elsewhere / still moving), pass (max deviation <= 2 radii: the generator's 'miss'),
deflect (otherwise: keeps moving on a different path, incl. bounce-back), with flags leave (ends outside the frame) and
contact (first frame of deviation). Env as the generator (CR_REAL, CR_TRACKS, CR_SCENE_DIR).
Usage: audit_sim.py DIR OUT_JSON [--max N]. CPU only, ~0.3 s per pair after the clip's tracks are cached."""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/path/to/project")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import eval_real as ER  # noqa: E402
import oracle_sprites as O  # noqa: E402
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402


def load_clip(c, trk_dir, scene_dir):
    raw = TR.drop_parts(TR.dedupe(O.tracks(ER.REAL / trk_dir / f"{c['id']}.npz")))
    raw = {n: d for n, d in raw.items() if (d["area"] > 0).sum() >= 10}
    raw = dict(sorted(raw.items(), key=lambda kv: -(kv[1]["area"] > 0).sum())[:6])
    cap = cv2.VideoCapture(str(ER.REAL / c["clip"]))
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    z = np.load(scene_dir / f"{c['id']}.npz") if (scene_dir / f"{c['id']}.npz").exists() else None
    scene = {"lab": z["lab"], "comps": list(z["comps"])} if z is not None else None
    if "t_launch" in c:
        for d in raw.values():
            d["area"][int(c["t_free"]) + 1:] = 0
    return raw, nfr, W, H, scene


def outcome(meta, clip, cache, trk_dir, scene_dir):
    c = clip
    if c["id"] not in cache:
        cache.clear(); cache[c["id"]] = load_clip(c, trk_dir, scene_dir)
    raw, nfr, W, H, scene = cache[c["id"]]
    iv = meta["iv"]; fps = float(c["fps"]); t_nat = int(iv["t_e"])
    te24 = int(round(t_nat * 24 / fps)); s0 = max(0, te24 - 8)
    idx = np.clip(np.round((s0 + np.arange(ER.T24)) * fps / 24).astype(int), 0, min(nfr - 1, int(c.get("t_free", 10 ** 6))))
    t_e = te24 - s0
    inputs = {}
    for n, d in raw.items():
        uv = d["uv"].astype(np.float32).copy(); uv[d["area"] <= 0] = np.nan
        inputs[n] = {"uv": uv[idx], "r": TR._radius(d["area"])}
    dl, static = ER.discs_for(iv)
    dl = dl[:: max(1, len(dl) // 8)][:8]
    cx, cy = np.mean([d_[0] for d_ in dl]), np.mean([d_[1] for d_ in dl])
    inputs[TR.INS] = {"uv": np.full((ER.T24, 2), np.nan, np.float32), "c": np.array([cx, cy], np.float32),
                      "r": float(max(d_[2] for d_ in dl)), "static": static, "discs": dl}
    none = {n: TR.fill(v["uv"]) for n, v in inputs.items() if n != TR.INS}
    phys = P.predict(inputs, t_e, ER.T24, scene=scene)
    m = iv["target_object"]
    f = {"t_e24": t_e, "mover": m, "iv_type": iv["type"], "meta_dev": meta.get("max_dev_r"), "meta_conseq": meta.get("consequential")}
    if m not in phys:
        f["cls"] = "unclear"; return f
    r = max(TR._radius(raw[m]["area"]), 1.0)
    a, b = TR.fill(np.asarray(phys[m], np.float64)), none[m].astype(np.float64)
    dev = np.linalg.norm(a[t_e:] - b[t_e:], axis=1) / r
    f["max_dev_r"] = float(np.nanmax(dev))
    dev_t = np.nonzero(dev > 0.5)[0]
    tc = t_e + int(dev_t[0]) if len(dev_t) else None
    f["contact"] = tc
    sp = np.r_[0, np.linalg.norm(np.diff(a, axis=0), axis=1)]
    spn = np.r_[0, np.linalg.norm(np.diff(b, axis=0), axis=1)]
    inside = (a[:, 0] >= 0) & (a[:, 0] < W) & (a[:, 1] >= 0) & (a[:, 1] < H)
    last = int(np.nonzero(inside)[0][-1]) if inside.any() else ER.T24 - 1
    f["leave"] = bool(last < ER.T24 - 1)
    f["v_pre"] = float(np.mean(sp[max(t_e - 4, 1):t_e + 1]))
    f["v_end"] = float(np.mean(sp[max(last - 5, 1):last + 1]))
    f["v_end_none"] = float(np.mean(spn[max(last - 5, 1):last + 1]))
    f["end_sep_r"] = float(np.linalg.norm(a[last] - b[last]) / r)
    f["end_dist_obs_r"] = float(min(np.hypot(a[last, 0] - x, a[last, 1] - y) - rd for x, y, rd in dl) / r)
    if tc is not None and tc + 3 < ER.T24:
        v0 = a[tc] - a[max(tc - 3, 0)]; v1 = a[min(tc + 6, ER.T24 - 1)] - a[tc + 1]
        den = np.linalg.norm(v0) * np.linalg.norm(v1)
        f["turn_deg"] = float(np.degrees(np.arccos(np.clip(v0 @ v1 / den, -1, 1)))) if den > 1e-6 else 0.0
    else:
        f["turn_deg"] = None
    chain = []
    for n in raw:
        if n == m or n not in phys:
            continue
        rn = max(TR._radius(raw[n]["area"]), 1.0)
        dn = np.linalg.norm(TR.fill(np.asarray(phys[n], np.float64))[t_e:] - none[n].astype(np.float64)[t_e:], axis=1) / rn
        chain.append(float(np.nanmax(dn)))
    f["chain_dev_r"] = max(chain) if chain else 0.0
    if f["max_dev_r"] <= 2.0:
        cls = "pass"
    elif f["chain_dev_r"] > 1.0:
        cls = "chain"
    elif (not f["leave"]) and f["v_end"] <= max(0.25 * f["v_pre"], 0.3) and f["end_dist_obs_r"] <= 2.0 and \
            (f["end_sep_r"] > 2.0 or f["v_end_none"] > 2 * f["v_end"] + 0.3):
        cls = "stop"
    else:
        cls = "deflect"
    f["cls"] = cls
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    trk_dir = os.environ.get("CR_TRACKS", "tracks_v3")
    scene_dir = ROOT / os.environ.get("CR_SCENE_DIR", "runs/scene_geo_v3b")
    man = json.loads((ER.REAL / "manifest.json").read_text())
    clips = {c["id"]: c for c in (man["clips"] if isinstance(man, dict) else man)}
    files = sorted(a.dir.glob("pair_*.npz"))
    if a.max: files = files[: a.max]
    files.sort(key=lambda f: f.stem.rsplit("_", 1)[0])  # group by clip so the track cache is hit
    rows = []
    cache = {}
    for fpath in files:
        try:
            z = np.load(fpath)
            meta = json.loads(bytes(z["meta"]).decode())
            f = outcome(meta, clips[meta["clip"]], cache, trk_dir, scene_dir)
        except Exception as e:  # noqa: BLE001
            f = {"cls": "error", "err": repr(e)}
        f["pair"] = fpath.stem; rows.append(f)
        print(fpath.stem, f["cls"], {k: round(v, 2) for k, v in f.items() if isinstance(v, float)}, f.get("leave"), f.get("err", ""), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=0))
    from collections import Counter
    print("classes", Counter(r["cls"] for r in rows))


if __name__ == "__main__":
    main()
