"""Round 5 review: depth-ordered compositing (painter's rule vs the obstacle), overlap-free TRK cases, learned = D4g s0.
Based on the r4gt builder below.

Blind review protocol check against GT (track round 4, option 1 of docs/reflection_track_round3.md).

TRK-Render static-obstacle cases (block / post / plank / stroke, dev + test) where the GT motion of at least one
object departs from the source after t_e. 32 cases, 8 per kind, seeded sample. Four variants per case, all through
the same compositor as the real-clip review (source sprites moved along tracks over a clean plate, the inserted
obstacle pasted on top without depth order -- its pixels are taken from the 3D target render, rev. 2 after the user
found the flat discs unreadable; temporal median of the target after t_e, so passing objects are not baked in):
  none      nothing reacts (source tracks),
  physics   track_physics2d,
  learned   D4 seed 0,
  gt        exact projected GT tracks.
Sprites are displaced by (track - track at the sprite frame), so GT (projected centres) and tracker-based tracks
(mask centroids) are rendered the same way. Presentation (same for all variants, clearer than review_r3): source
upscaled to 1280x720, 2x2 grid of 960x540 panels (1920x1080), all frames at full speed (24 fps). Fallback obstacle
with a dark outline. Writes runs/review_r4gt/{videos/<case>.mp4, key.json (not for the rater), pairs.json}.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_trk as ET  # noqa: E402
import oracle_sprites as O  # noqa: E402
import track_model as M  # noqa: E402
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402

OUT = ET.ROOT / (sys.argv[1] if len(sys.argv) > 1 else "runs/review_r5b")
W, H = 1280, 720
KINDS = ("block", "post", "plank", "stroke")
PER_KIND = 8


def affected(c_gt, t_e, thr=5.0):
    for n, v in c_gt["inputs"].items():
        if n == TR.INS or n not in c_gt["gt"]:
            continue
        d = np.linalg.norm(c_gt["gt"][n][t_e:] - TR.fill(v["uv"])[t_e:], axis=-1)
        if np.nanmax(d, initial=0) > thr:
            return True
    return False


def obstacle_layer(src, tgt, discs, t_e, thr=22):
    """Pixels of the rendered 3D obstacle (with its shadow), round 5b: difference between source and target render
    one frame after the insertion, when scene objects are still where they are in the source (overlap-free cases:
    no object touches the obstacle yet), restricted to a box around the intervention discs; holes closed. Unlike the
    temporal median it cannot contain a scene object's later (GT) position."""
    d = np.array(discs)
    m = int(1.5 * d[:, 2].max()) + 24
    x0, y0 = max(int((d[:, 0] - d[:, 2]).min()) - m, 0), max(int((d[:, 1] - d[:, 2]).min()) - m, 0)
    x1, y1 = min(int((d[:, 0] + d[:, 2]).max()) + m, W), min(int((d[:, 1] + d[:, 2]).max()) + m, H)
    for t in (min(t_e + 1, len(tgt) - 1), t_e):
        diff = np.abs(src[t].astype(np.int16) - tgt[t].astype(np.int16)).max(-1) > thr
        box = np.zeros_like(diff)
        box[y0:y1, x0:x1] = True
        diff = cv2.morphologyEx((diff & box).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        diff = cv2.morphologyEx(diff, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(diff)
        cv2.drawContours(filled, cnts, -1, 1, -1)
        filled = cv2.dilate(filled, np.ones((5, 5), np.uint8)).astype(bool)
        if filled.sum() > 200:
            return filled, tgt[t].copy()
    return None, None


def obstacle_layer_median(tgt, tgt_cover, plate, discs, t_e, thr=22):
    """r4gt / r5 layer, kept only for the leak check (`check_layer_leak.py`). Where an object covers a pixel in
    every target frame (it rests next to the obstacle) the fallback median bakes it in, leaking the GT end state.
    Pixels of the rendered 3D obstacle (with its shadow): per-pixel temporal median of the target render after the
    insertion (moving objects pass, the static obstacle stays) compared with the source clean plate, restricted to a
    box around the intervention discs; holes are closed. One static layer for all frames."""
    d = np.array(discs)
    m = int(1.5 * d[:, 2].max()) + 24
    x0, y0 = max(int((d[:, 0] - d[:, 2]).min()) - m, 0), max(int((d[:, 1] - d[:, 2]).min()) - m, 0)
    x1, y1 = min(int((d[:, 0] + d[:, 2]).max()) + m, W), min(int((d[:, 1] + d[:, 2]).max()) + m, H)
    med = plate.copy()
    win = tgt[t_e:, y0:y1, x0:x1].astype(np.float32)
    win[tgt_cover[t_e:, y0:y1, x0:x1]] = np.nan  # scene objects (target tracker masks) never enter the layer
    with np.errstate(all="ignore"):
        mw = np.nanmedian(win, axis=0)
    holes = np.isnan(mw[..., 0])
    mw[holes] = np.median(tgt[t_e:, y0:y1, x0:x1], axis=0)[holes]
    med[y0:y1, x0:x1] = mw.clip(0, 255).astype(np.uint8)
    diff = np.abs(med.astype(np.int16) - plate.astype(np.int16)).max(-1) > thr
    k = np.ones((5, 5), np.uint8)
    diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    diff = cv2.morphologyEx(diff, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(diff)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    filled = cv2.dilate(filled, k).astype(bool)
    return (filled, med) if filled.sum() > 200 else (None, None)


def behind(pos, discs):
    """Painter's rule on a tabletop seen from above-front: a sprite whose centre is higher in the image (smaller y)
    than the nearest intervention disc's centre is farther from the camera, so the obstacle is drawn over it."""
    d = np.asarray(discs, float)
    k = int(np.argmin(np.linalg.norm(d[:, :2] - pos, axis=-1)))
    return pos[1] < d[k, 1]


def composite(src, raw, pred, ref, discs, t_e, plate, obst=(None, None), depth_order=True):
    """src: T x H x W x 3 at 1280x720; raw: tracker tracks (masks); pred / ref: name -> T x 2 (1280 coords).
    depth_order: sprites behind the obstacle are drawn before it, sprites in front after it (round 5); False draws the
    obstacle over everything (review_r3 / r4gt)."""
    out = src.copy()
    sprites = {}
    for n, d in raw.items():
        if n not in pred:
            continue
        f0 = max(0, min(t_e - 1, int(np.argmax(d["area"] > 0))))
        if d["area"][f0] <= 0 or np.isnan(ref[n][f0]).any():
            continue
        mm = cv2.erode(O.full(d["mask"][f0], W, H).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ys, xs = np.nonzero(mm)
        if len(xs):
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            sprites[n] = (src[f0][y0:y1, x0:x1].copy(), mm[y0:y1, x0:x1], np.array([x0, y0], float), ref[n][f0])
    mask, pix = obst

    def paste(fr, n, j):
        img, mm, tl, r0 = sprites[n]
        x0, y0 = (tl + pred[n][j] - r0).round().astype(int)
        h, w = mm.shape
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
        if xa < xb and ya < yb:
            sub = mm[ya - y0:yb - y0, xa - x0:xb - x0]
            fr[ya:yb, xa:xb][sub] = img[ya - y0:yb - y0, xa - x0:xb - x0][sub]

    def draw_obstacle(fr):
        if mask is not None:
            fr[mask] = pix[mask]
            return
        for x, y, r in discs:  # fallback: flat discs with an outline
            cv2.circle(fr, (int(x), int(y)), int(r) + 2, (30, 30, 30), -1, cv2.LINE_AA)
        for x, y, r in discs:
            cv2.circle(fr, (int(x), int(y)), int(r), (200, 60, 200), -1, cv2.LINE_AA)

    for j in range(t_e, len(src)):
        fr = plate.copy()
        live = [n for n in sorted(sprites, key=lambda n: np.nan_to_num(pred[n][j, 1])) if not np.isnan(pred[n][j]).any()]
        back = [n for n in live if depth_order and behind(pred[n][j], discs)]
        for n in back:
            paste(fr, n, j)
        draw_obstacle(fr)
        for n in live:
            if n not in back:
                paste(fr, n, j)
        out[j] = fr
    return out


def main():
    net = M.load(ET.ROOT / "runs/track_model/d4g_s0/model.pt")
    cands = {k: [] for k in KINDS}
    for split in ("dev", "test"):
        for d in sorted((ET.ROOT / "data/trk_render" / split).glob("case_*")):
            if not (d / "target_tracks.npz").exists():
                continue
            meta = json.loads((d / "meta.json").read_text())
            if meta["kind"] not in KINDS:
                continue
            c_trk, c_gt, _ = ET.load_case(d)
            if ET.ejected(d):  # round 5: overlap-free cases only
                continue
            if len(c_trk["inputs"]) >= 2 and affected(c_gt, c_trk["t_e"]):
                cands[meta["kind"]].append(d)
    rng = np.random.default_rng(20261021)
    chosen = []
    for k in KINDS:
        print(k, "candidates", len(cands[k]), flush=True)
        chosen += [cands[k][i] for i in sorted(rng.choice(len(cands[k]), min(PER_KIND, len(cands[k])), replace=False))]
    (OUT / "videos").mkdir(parents=True, exist_ok=True)
    key, pairs, n_fallback = {}, [], 0
    for d in chosen:
        c_trk, c_gt, meta = ET.load_case(d)
        t_e, T = c_trk["t_e"], c_trk["T"]
        inp = c_trk["inputs"]
        src_ref = {n: TR.fill(v["uv"]) for n, v in inp.items() if n != TR.INS}
        g = np.load(d / "gt.npz")
        preds = {"none": src_ref,
                 "physics": P.predict(inp, t_e, T),
                 "learned": M.predict(net, inp, t_e, T, W, H),
                 "gt": {n: c_gt["gt"][n] for n in src_ref if n in c_gt["gt"]}}
        refs = {"none": src_ref, "physics": src_ref, "learned": src_ref,
                "gt": {n: g["src_uv"][int(n[3:])] for n in preds["gt"]}}
        src = np.stack(list(iio.imiter(d / "source.mp4")))[:T]
        src = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC) for f in src])
        raw = O.tracks(d / "source_tracks.npz")
        cover = np.zeros(src.shape[:3], bool)
        for n, tr in raw.items():
            for j in range(T):
                if tr["area"][j] > 0:
                    cover[j] |= cv2.dilate(O.full(tr["mask"][j], W, H).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
        plate = O.clean_plate(src, cover)
        discs = [tuple(map(float, x)) for x in g["discs"]]
        tgt = np.stack(list(iio.imiter(d / "target.mp4")))[:T]
        tgt = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC) for f in tgt])
        tgt_cover = np.zeros(tgt.shape[:3], bool)
        for n, tr in O.tracks(d / "target_tracks.npz").items():
            if n == "ins":  # the inserted obstacle itself
                continue
            for j in range(min(T, len(tr["area"]))):
                if tr["area"][j] > 0:
                    tgt_cover[j] |= cv2.dilate(O.full(tr["mask"][j], W, H).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        obst = obstacle_layer(src, tgt, discs, t_e)
        n_fallback += obst[0] is None
        pid = f"{d.parent.name}_{d.name}"
        order = list(np.random.default_rng(int(hashlib.md5(pid.encode()).hexdigest()[:8], 16)).permutation(["none", "physics", "learned", "gt"]))
        vids = [composite(src, raw, {n: np.asarray(v, np.float64) for n, v in preds[o].items()},
                          {n: np.asarray(v, np.float64) for n, v in refs[o].items()}, discs, t_e, plate, obst) for o in order]
        panels = []
        for v, lab in zip(vids, "ABCD"):
            p = np.stack([cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in v])
            for f in p:
                cv2.rectangle(f, (8, 8), (70, 78), (0, 0, 0), -1)
                cv2.putText(f, lab, (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 0), 4, cv2.LINE_AA)
                cv2.rectangle(f, (0, 0), (959, 539), (255, 255, 255), 2)
            panels.append(p)
        grid = np.concatenate([np.concatenate(panels[:2], 2), np.concatenate(panels[2:], 2)], 1)
        iio.imwrite(OUT / "videos" / f"{pid}.mp4", grid, fps=24, codec="libx264", quality=9, macro_block_size=8)
        key[pid] = dict(zip("ABCD", order))
        pairs.append({"pair": pid, "clip": pid, "intervention": meta["kind"]})
        print(pid, meta["kind"], key[pid], flush=True)
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    (OUT / "pairs.json").write_text(json.dumps(pairs, indent=1))
    print(len(pairs), "cases; obstacle layer fell back to discs in", n_fallback)


if __name__ == "__main__":
    main()
