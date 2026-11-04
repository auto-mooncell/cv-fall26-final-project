"""Blind human review package for the real-video set (round 3, option 4).

For every clip / intervention pair of data/real_eval with at least one tracked object whose source path meets
the intervention, render three variants on the predictors' timeline (24 fps, 96 frames):
  none      the intervention appears, nothing reacts (paste-only),
  physics   explicit image-plane physics (track_physics2d),
  learned   the learned track model (D4),
composite them side by side in a random order (A | B | C, seeded per pair) and write
runs/review_r3/videos/<pair>.mp4 plus key.json (pair -> order; not to be opened by the rater) and pairs.json
(what the rater sees: clip, intervention text, expected-consequence hint withheld).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pcve_paste as E  # noqa: E402
import eval_real as ER  # noqa: E402
import oracle_sprites as O  # noqa: E402
import plausibility as PL  # noqa: E402
import track_model as M  # noqa: E402
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402

R6B = "--r6b" in sys.argv
if R6B and "--r6" not in sys.argv:
    sys.argv.append("--r6")
OUT = E.ROOT / ("runs/review_r6d" if "--out-r6d" in sys.argv else "runs/review_r6c" if "--out-r6c" in sys.argv else "runs/review_r6b" if R6B else "runs/review_r6" if "--r6" in sys.argv else "runs/review_r3e" if "--contact" in sys.argv else "runs/review_r3")
LABEL = {"A": (40, 40, 40), "B": (40, 40, 40), "C": (40, 40, 40)}
# round 12: `--save-inputs DIR [--pairs a,b,...]` (with --r6b) saves source / none / physics (960x540, 24 fps) per pair
# for the end-to-end editors instead of writing review videos
SAVE = Path(sys.argv[sys.argv.index("--save-inputs") + 1]) if "--save-inputs" in sys.argv else None
ONLY = set(sys.argv[sys.argv.index("--pairs") + 1].split(",")) if "--pairs" in sys.argv else None


# round 18 QA (strips of every pair): clips whose tracks follow the wrong thing in v2 and v3 are left out
TRACK_FAIL = {"piq_roll_in_box_left": "the moving track follows the launcher edge, not the ball"}


def render_pred(video, idx, raw, pred, iv, static, t_e, W, H, plate, discs=None):
    """Composite one variant. With `discs` (round 6), the inserted shape is drawn with a painter's rule: sprites whose
    centre is higher in the image than the nearest (shifted) intervention disc are drawn before the shape (hidden by
    it), the others after it. Without `discs` the shape is drawn over everything (review_r3)."""
    vid = video[idx].copy()
    sprites = {}
    for n, d in raw.items():
        f0 = int(np.argmax(d["area"] > 0))
        mm = cv2.erode(O.full(d["mask"][f0], W, H).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ys, xs = np.nonzero(mm)
        if len(xs):
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            sprites[n] = (video[f0][y0:y1, x0:x1].copy(), mm[y0:y1, x0:x1], np.array([xs.mean() - x0, ys.mean() - y0]))

    def paste(fr, n, j):
        img, mm, cc = sprites[n]
        x0, y0 = int(round(pred[n][j, 0] - cc[0])), int(round(pred[n][j, 1] - cc[1]))
        h, w = mm.shape
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
        if xa < xb and ya < yb:
            sub = mm[ya - y0:yb - y0, xa - x0:xb - x0]
            fr[ya:yb, xa:xb][sub] = img[ya - y0:yb - y0, xa - x0:xb - x0][sub]

    for j in range(len(idx)):
        fr = plate.copy() if j >= t_e else vid[j]
        if j >= t_e:
            shift = (0.0, 0.0) if static else tuple(pred[TR.INS][j] - pred[TR.INS][t_e])
            live = [n for n in sorted(sprites, key=lambda n: pred[n][j, 1]) if not np.isnan(pred[n][j]).any()]
            back = []
            if discs is not None:
                dd = np.array([(x + shift[0], y + shift[1]) for x, y, _ in discs])
                back = [n for n in live if pred[n][j, 1] < dd[int(np.argmin(np.linalg.norm(dd - pred[n][j], axis=-1))), 1]]
            for n in back:
                paste(fr, n, j)
            ER.draw(fr, iv, shift)
            for n in live:
                if n not in back:
                    paste(fr, n, j)
        vid[j] = fr
    return vid


def main():
    net = M.load(E.ROOT / ("runs/track_model/d4g_s0/model.pt" if "--r6" in sys.argv else "runs/track_model/d4_static/model.pt"))
    m = json.loads((ER.REAL / "manifest.json").read_text())
    clips = m["clips"] if isinstance(m, dict) else m
    if SAVE is None:
        (OUT / "videos").mkdir(parents=True, exist_ok=True)
    key, pairs = {}, []
    for c in clips:
        tf = ER.REAL / os.environ.get("CR_TRACKS", "tracks") / f"{c['id']}.npz"  # round 18: tracks_v3
        if not tf.exists():
            continue
        raw = TR.dedupe(O.tracks(tf))
        if os.environ.get("CR_PARTS") == "1":  # round 18: a tracked part of another object is not an object
            raw = TR.drop_parts(raw)
        raw = {n: d for n, d in raw.items() if (d["area"] > 0).sum() >= 10}
        raw = dict(sorted(raw.items(), key=lambda kv: -(kv[1]["area"] > 0).sum())[:6])
        if not raw:
            continue
        video = E.read(ER.REAL / c["clip"])
        H, W = video.shape[1:3]
        fps = float(c["fps"])
        first = min(int(np.argmax(d["area"] > 0)) for d in raw.values())
        for k, iv in enumerate(c["interventions"]):
            if ONLY is not None and f"{c['id']}__{k}" not in ONLY:
                continue
            if os.environ.get("R25_POS"):  # round 25h: the box moved onto the mover's ground-contact line (default off)
                iv = {**iv, "position_xy": [float(v) for v in os.environ["R25_POS"].split(",")]}
            if os.environ.get("CR_TRACKS") == "tracks_v3" and c["id"] in TRACK_FAIL:  # round 18 QA
                continue
            t_nat = max(iv["t_e"], first + 3)
            if t_nat > iv.get("t_contact_est", 10 ** 6) - 3:
                continue
            te24 = int(round(t_nat * 24 / fps))
            s0 = max(0, te24 - 8)
            idx = np.clip(np.round((s0 + np.arange(ER.T24)) * fps / 24).astype(int), 0, len(video) - 1)
            t_e = te24 - s0
            inputs = {}
            for n, d in raw.items():
                uv = d["uv"].astype(np.float32).copy()
                uv[d["area"] <= 0] = np.nan
                inputs[n] = {"uv": uv[idx], "r": TR._radius(d["area"])}
            dl, static = ER.discs_for(iv)
            dl = dl[:: max(1, len(dl) // 8)][:8]
            cx, cy = np.mean([d[0] for d in dl]), np.mean([d[1] for d in dl])
            inputs[TR.INS] = {"uv": np.full((ER.T24, 2), np.nan, np.float32), "c": np.array([cx, cy], np.float32),
                              "r": float(max(d[2] for d in dl)), "static": static, "discs": dl}
            r25_op = os.environ.get("R25_OP")  # round 25: delete / replace an existing object instead of inserting one
            phys_inputs = inputs
            if r25_op:
                tgt_in = inputs.pop(os.environ["R25_TARGET"], None)  # the track model and the none arm no longer see it
                if r25_op == "delete":
                    cx = cy = -1e4
                    inputs[TR.INS] = {"uv": np.full((ER.T24, 2), np.nan, np.float32), "c": np.array([cx, cy], np.float32),
                                      "r": 1.0, "static": True, "discs": [(cx, cy, 1.0)], "op": "delete",
                                      "target": os.environ["R25_TARGET"]}
                    # the physics keeps the object with op "delete": its source contacts are then not replayed (a mover
                    # that bounced off it in the source continues freely); its own track is dropped before rendering
                    phys_inputs = {**inputs, os.environ["R25_TARGET"]: tgt_in}
                else:  # replace: a static box obstacle where the object was
                    bx, by, bw, bh = (float(v) for v in os.environ["R25_BOX"].split(","))
                    dl, static = ER.discs_for({"type": "box", "position_xy": [bx, by], "size": {"w": bw, "h": bh}})
                    dl = dl[:: max(1, len(dl) // 8)][:8]
                    cx, cy = np.mean([d[0] for d in dl]), np.mean([d[1] for d in dl])
                    inputs[TR.INS] = {"uv": np.full((ER.T24, 2), np.nan, np.float32), "c": np.array([cx, cy], np.float32),
                                      "r": float(max(d[2] for d in dl)), "static": True, "discs": dl}
            none = {**{n: TR.fill(v["uv"]) for n, v in inputs.items() if n != TR.INS},
                    TR.INS: np.repeat(np.array([[cx, cy]], np.float32), ER.T24, 0)}
            if not r25_op and not PL.score(none, inputs, t_e)["n_affected"]:
                continue
            scene = None
            if os.environ.get("CR_SCENE") == "1":  # round 18: static scene geometry (scripts/scene_probe.py) in the physics
                z = np.load(E.ROOT / os.environ.get("CR_SCENE_DIR", "runs/scene_geo") / f"{c['id']}.npz")
                scene = {"lab": z["lab"], "comps": list(z["comps"])}
            yh = P.horizon_from_tracks(raw, H) if os.environ.get("CR_PERSP") == "1" else None  # round 19: ground plane
            if yh is not None:
                ym = float(np.median(np.concatenate([d["uv"][d["area"] > 0, 1] for d in raw.values()])))
                phys = P.predict_persp(inputs, t_e, ER.T24, P.Persp(yh, W, H, ym), scene=scene)
                print(pid_ := f"{c['id']}__{k}", "horizon y", round(yh, 1), flush=True)
            else:
                phys = P.predict(phys_inputs, t_e, ER.T24, scene=scene)
                if r25_op:
                    phys = {k: v for k, v in phys.items() if k != os.environ["R25_TARGET"]}
            import composite_real as CR0
            CR0.PERSP_YH = yh
            preds = {"none": none, "physics": phys, "learned": M.predict(net, inputs, t_e, ER.T24, W, H)}
            if "--contact" in sys.argv:  # option E: learned + contact layer replaces learned
                import contact_layer as CL
                preds["learned"] = CL.apply(preds["learned"], inputs, t_e)
            src = video[idx]
            cover = np.zeros(src.shape[:3], bool)
            for n, d in raw.items():
                for j, t in enumerate(idx):
                    if d["area"][t] > 0:
                        cover[j] |= cv2.dilate(O.full(d["mask"][t], W, H).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
            if "--r6" in sys.argv:  # round 6: wider cover so object edges / lost frames leave no ghost (6b: 25 px, +-2 frames; 41 / +-6 left large never-uncovered, inpainted patches)
                CW, CT = (25, 2) if R6B else (41, 6)
                big = np.zeros_like(cover)
                for n, d in raw.items():
                    for j, t in enumerate(idx):
                        if d["area"][t] > 0:
                            big[j] |= cv2.dilate(O.full(d["mask"][t], W, H).astype(np.uint8), np.ones((CW, CW), np.uint8)).astype(bool)
                if os.environ.get("CR_COVER3R") == "1":  # round 18: blur / shadow of slow objects leaked into the plate
                    for n, d in raw.items():
                        r_ = TR._radius(d["area"])
                        r3 = int(round(3.0 * r_))
                        vis_ = d["area"][idx] > 0
                        if vis_.sum() < 2 or np.ptp(d["uv"][idx][vis_], axis=0).max() < 2 * r_:
                            continue  # objects resting throughout keep the tight cover (a 3r disc would only be inpainted)
                        for j, t in enumerate(idx):
                            if d["area"][t] > 0:
                                cv2.circle(big[j].view(np.uint8), (int(d["uv"][t][0]), int(d["uv"][t][1])), r3, 1, -1)
                cover = big.copy()
                for s_ in range(1, CT + 1):
                    cover[s_:] |= big[:-s_]
                    cover[:-s_] |= big[s_:]
            plate = O.clean_plate(src, cover)
            pid = f"{c['id']}__{k}"
            salt = "R6" if "--r6" in sys.argv else "E" if "--contact" in sys.argv else ""  # a new random order per review
            order = list(np.random.default_rng(int(hashlib.md5((pid + salt).encode()).hexdigest()[:8], 16)).permutation(["none", "physics", "learned"]))
            if R6B:  # round 6b: minimal-edit compositor with sharp sprites and shaded inserted objects
                import composite_real as CR
                vids = [CR.render(video, idx, raw, preds[o], iv, static, t_e, plate, dl, TR.INS, ER.discs_for) for o in order]
                if SAVE is not None:  # round 12: inputs of the end-to-end editors on real clips (scripts/e2e_real.py)
                    import imageio.v3 as iio
                    d = SAVE / (pid + os.environ.get("R25_TAG", ""))
                    d.mkdir(parents=True, exist_ok=True)
                    by = dict(zip(order, vids))
                    for name, v in (("src", video[idx]), ("none", by["none"]), ("physics", by["physics"])) + (((("learned", by["learned"]),) if os.environ.get("R25_PATCH") else ())):
                        v = np.stack([cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in v])
                        iio.imwrite(d / f"{name}.mp4", v, fps=24, codec="libx264", quality=9, macro_block_size=8)
                    (d / "meta.json").write_text(json.dumps({"pair": pid + os.environ.get("R25_TAG", ""), "t_e": int(t_e), "frames": len(idx)}))
                    print(pid, "inputs saved", flush=True)
                    continue
            else:
                vids = [render_pred(video, idx, raw, preds[o], iv, static, t_e, W, H, plate, dl if "--r6" in sys.argv else None) for o in order]
            if "--r6" in sys.argv:  # 2x2 of 960x540 panels at full speed; D = the unedited source, labelled, not a choice
                panels = []
                for v, lab in zip(vids + [video[idx]], ["A", "B", "C", "原视频"]):
                    p = np.stack([cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in v])
                    for f in p:
                        tw = 62 if len(lab) == 1 else 150
                        cv2.rectangle(f, (8, 8), (8 + tw, 78), (0, 0, 0), -1)
                        if len(lab) == 1:
                            cv2.putText(f, lab, (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 0), 4, cv2.LINE_AA)
                        else:
                            cv2.putText(f, "SOURCE", (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (200, 200, 200), 2, cv2.LINE_AA)
                        cv2.rectangle(f, (0, 0), (959, 539), (255, 255, 255), 2)
                    panels.append(p)
                grid = np.concatenate([np.concatenate(panels[:2], 2), np.concatenate(panels[2:], 2)], 1)
                import imageio.v3 as iio
                iio.imwrite(OUT / "videos" / f"{pid}.mp4", grid, fps=24, codec="libx264", quality=9, macro_block_size=8)
            else:
                small = [np.stack([cv2.resize(f, (W // 2, H // 2)) for f in v]) for v in vids]
                for v, lab in zip(small, "ABC"):
                    for f in v:
                        cv2.putText(f, lab, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 0), 3)
                E.write(OUT / "videos" / f"{pid}.mp4", np.concatenate(small, axis=2), fps=12)
            key[pid] = dict(zip("ABC", order))
            pairs.append({"pair": pid, "clip": c["id"], "intervention": iv["type"], "t_e_shift": t_nat - iv["t_e"]})
            print(pid, key[pid], flush=True)
    if SAVE is not None:  # inputs only: leave the existing review package untouched
        return
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    (OUT / "pairs.json").write_text(json.dumps(pairs, indent=1))
    print(len(pairs), "pairs")


if __name__ == "__main__":
    main()
