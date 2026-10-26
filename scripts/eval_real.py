"""Run track predictors on the real-video eval set (data/real_eval), score GT-free plausibility (v2, a
necessary-condition check, not a ranking) and render composites for visual review.

Each clip is put on the predictors' timeline: 24 fps, a 96-frame window starting 8 frames (24 fps) before the
intervention's t_e, by nearest-frame resampling of video and tracks. Interventions become discs: box ->
one static disc (r = (w + h) / 4), ball -> one dynamic disc, plank / stroke -> a chain of static discs
(r = thickness / 2 or width / 2, at least 6 px). Renders: source pixels moved along predicted tracks over a
clean plate, the intervention drawn as a flat shape (it has no source appearance).
Writes runs/real_eval/<tag>/<clip>__<k>.mp4 and runs/real_eval/<tag>/scores.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import eval_pcve_paste as E  # noqa: E402
import oracle_sprites as O  # noqa: E402
import plausibility as PL  # noqa: E402
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402

REAL = E.ROOT / __import__("os").environ.get("CR_REAL", "data/real_eval")  # round 19: real_eval_v2
T24 = 96
BOX_DISCS = False


def discs_for(iv: dict) -> tuple[list, bool]:
    x, y = iv["position_xy"]
    s = iv["size"]
    if iv["type"] == "box" and BOX_DISCS:  # D5 encoding: 8 discs covering the rectangle
        r = min(s["w"], s["h"]) / 4
        return [(x + dx * s["w"] / 4, y + dy * s["h"] / 4, r) for dx, dy in
                ((-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0))], True
    if iv["type"] == "box":
        return [(x, y, (s["w"] + s["h"]) / 4)], True
    if iv["type"] == "ball":
        return [(x, y, s["radius"])], False
    if iv["type"] == "plank":
        a = np.radians(s["angle_deg"])
        pts = [(x - s["length"] / 2 * np.cos(a), y - s["length"] / 2 * np.sin(a)), (x + s["length"] / 2 * np.cos(a), y + s["length"] / 2 * np.sin(a))]
        r = max(s["thickness"] / 2, 6)
    else:
        pts, r = [tuple(p) for p in s["points"]], max(s["width"] / 2, 6)
    out = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = max(2, int(np.hypot(x1 - x0, y1 - y0) / r))
        out += [(x0 + a_ * (x1 - x0), y0 + a_ * (y1 - y0), r) for a_ in np.linspace(0, 1, n)]
    return out, True


def draw(frame, iv, centre_shift=(0.0, 0.0)):
    x, y = iv["position_xy"][0] + centre_shift[0], iv["position_xy"][1] + centre_shift[1]
    s = iv["size"]
    if iv["type"] == "box":
        cv2.rectangle(frame, (int(x - s["w"] / 2), int(y - s["h"] / 2)), (int(x + s["w"] / 2), int(y + s["h"] / 2)), (90, 90, 200), -1)
    elif iv["type"] == "ball":
        cv2.circle(frame, (int(x), int(y)), int(s["radius"]), (40, 40, 220), -1)
    else:
        for xx, yy, r in discs_for(iv)[0]:
            cv2.circle(frame, (int(xx), int(yy)), int(r), (200, 60, 200), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--learned", type=Path, default=E.ROOT / "runs/track_model/v1/model.pt")
    ap.add_argument("--render", type=int, default=12, help="render this many clip/intervention pairs")
    ap.add_argument("--box-discs", action="store_true", help="D5: boxes as 8 discs (match the model's training)")
    a = ap.parse_args()
    global BOX_DISCS
    BOX_DISCS = a.box_discs
    import track_model as M
    net = M.load(a.learned)
    m = json.loads((REAL / "manifest.json").read_text())
    clips = m["clips"] if isinstance(m, dict) else m
    out_dir = E.ROOT / "runs/real_eval" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, rendered = [], 0
    for c in clips:
        tf = REAL / "tracks" / f"{c['id']}.npz"
        if not tf.exists():
            continue
        raw = TR.dedupe(O.tracks(tf))
        raw = {n: d for n, d in raw.items() if (d["area"] > 0).sum() >= 10}
        raw = dict(sorted(raw.items(), key=lambda kv: -(kv[1]["area"] > 0).sum())[:6])  # model takes <= 6 objects
        if not raw:
            continue
        video = E.read(REAL / c["clip"])
        H, W = video.shape[1:3]
        fps = float(c["fps"])
        first = min(int(np.argmax(d["area"] > 0)) for d in raw.values())
        for k, iv in enumerate(c["interventions"]):
            t_e_native = max(iv["t_e"], first + 3)  # tracks start at the seeding frame; need a few for velocity
            if t_e_native > iv.get("t_contact_est", 10 ** 6) - 3:
                print("skip (tracks start too late for this intervention):", c["id"], k, flush=True)
                continue
            te24 = int(round(t_e_native * 24 / fps))
            s0 = max(0, te24 - 8)
            idx = np.clip(np.round((s0 + np.arange(T24)) * fps / 24).astype(int), 0, len(video) - 1)
            t_e = te24 - s0
            inputs = {}
            for n, d in raw.items():
                uv = d["uv"].astype(np.float32).copy()
                uv[d["area"] <= 0] = np.nan
                inputs[n] = {"uv": uv[idx], "r": TR._radius(d["area"])}
            dl, static = discs_for(iv)
            dl = dl[:: max(1, len(dl) // 8)][:8]
            cx, cy = np.mean([d[0] for d in dl]), np.mean([d[1] for d in dl])
            inputs[TR.INS] = {"uv": np.full((T24, 2), np.nan, np.float32), "c": np.array([cx, cy], np.float32),
                              "r": float(max(d[2] for d in dl)), "static": static, "discs": dl}
            preds = {"null": {**{n: TR.fill(v["uv"]) for n, v in inputs.items() if n != TR.INS},
                              TR.INS: np.repeat(np.array([[cx, cy]], np.float32), T24, 0)},
                     "physics2d": P.predict(inputs, t_e, T24),
                     "learned": M.predict(net, inputs, t_e, T24, W, H)}
            import contact_layer as CL
            preds["learned+E"] = CL.apply(preds["learned"], inputs, t_e)
            for name, p in preds.items():
                s = PL.score(p, inputs, t_e)
                rows.append({"clip": c["id"], "k": k, "type": iv["type"], "pred": name, "t_e_shift": t_e_native - iv["t_e"],
                             **{q: (round(v, 3) if isinstance(v, float) else v) for q, v in s.items()}})
            if rendered < a.render and any(r["n_affected"] for r in rows[-3:]):
                rendered += 1
                src = video[idx]
                cover = np.zeros(src.shape[:3], bool)
                for n, d in raw.items():
                    for j, t in enumerate(idx):
                        if d["area"][t] > 0:
                            cover[j] |= cv2.dilate(O.full(d["mask"][t], W, H).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
                plate = O.clean_plate(src, cover)
                for name in ("physics2d", "learned"):
                    p = preds[name]
                    vid = src.copy()
                    sprites = {}
                    for n, d in raw.items():
                        f0 = int(np.argmax(d["area"] > 0))
                        mm = cv2.erode(O.full(d["mask"][f0], W, H).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                        ys, xs = np.nonzero(mm)
                        if len(xs):
                            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                            sprites[n] = (video[f0][y0:y1, x0:x1].copy(), mm[y0:y1, x0:x1], np.array([xs.mean() - x0, ys.mean() - y0]))
                    for j in range(t_e, T24):
                        fr = plate.copy()
                        for n in sorted(sprites, key=lambda n: p[n][j, 1]):
                            img, mm, cc = sprites[n]
                            x0, y0 = int(round(p[n][j, 0] - cc[0])), int(round(p[n][j, 1] - cc[1]))
                            h, w = mm.shape
                            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
                            if xa < xb and ya < yb:
                                sub = mm[ya - y0:yb - y0, xa - x0:xb - x0]
                                fr[ya:yb, xa:xb][sub] = img[ya - y0:yb - y0, xa - x0:xb - x0][sub]
                        shift = (0.0, 0.0) if static else tuple(p[TR.INS][j] - p[TR.INS][t_e])
                        draw(fr, iv, shift)
                        vid[j] = fr
                    E.write(out_dir / f"{c['id']}__{k}__{name}.mp4", vid, fps=24)
            print(rows[-3:], flush=True)
    (out_dir / "scores.json").write_text(json.dumps(rows, indent=1))
    for name in ("null", "physics2d", "learned", "learned+E"):
        sel = [r for r in rows if r["pred"] == name and r["n_affected"]]
        print(f"{name:10s} n={len(sel)} plaus {np.nanmean([r['plausibility'] for r in sel]):.3f} pen {np.nanmean([r['penetration'] for r in sel]):.2f} "
              f"resp {np.nanmean([r['response'] for r in sel]):.2f} energy {np.nanmean([r['energy'] for r in sel]):.2f} "
              f"pres {np.nanmean([r['preservation'] for r in sel]):.2f}")
    print("pairs with no affected object (intervention misses every tracked path):",
          sum(1 for r in rows if r["pred"] == "null" and not r["n_affected"]), "of", sum(1 for r in rows if r["pred"] == "null"))


if __name__ == "__main__":
    main()
