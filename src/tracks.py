"""Track-space interface for PCVE ADD cases: predictor inputs, GT tracks, metrics, and a compositing renderer.

A motion predictor sees only what a real-video system would have:
  - the source video's object tracks (GroundedSAM2 on the source clip; keyed by source track name),
    each with a pixel radius from its median mask area,
  - the inserted object's 2D geometry at t_e (largest component of the naive-paste mask: centroid, radius,
    and the mask itself), keyed INS,
and returns {key: (T, 2) pixel centroids} for every source object and INS.
GT counterfactual tracks come from GroundedSAM2 on the edited render, matched to source names by position
(`oracle_sprites.match`); the unmatched GT object is INS.

Metrics (no generator and no tracker in the loop):
  track_error  mean over objects of the mean L2 pixel error for frames >= t_e where GT is visible, / width
  track_pes    1 - TE(pred) / TE(null), floored at -1, null = paste_only (sources as filmed, INS static)
`render` composites source pixels along predicted tracks over a clean plate (same as the sprite oracle).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pcve_paste as E  # noqa: E402
import oracle_sprites as O  # noqa: E402

INS = "__inserted__"


def fill(uv: np.ndarray) -> np.ndarray:
    """Interpolate NaN rows (hold the ends)."""
    ok = ~np.isnan(uv[:, 0])
    if ok.all() or not ok.any():
        return uv.copy()
    idx = np.arange(len(uv))
    return np.stack([np.interp(idx, idx[ok], uv[ok, k]) for k in range(2)], 1).astype(np.float32)


def _nan_uv(d: dict) -> np.ndarray:
    uv = d["uv"].astype(np.float32).copy()
    uv[d["area"] <= 0] = np.nan
    return uv


def _radius(area: np.ndarray) -> float:
    a = area[area > 0]
    return float(np.sqrt(np.median(a) / np.pi)) if len(a) else 0.0


def dedupe(trk: dict) -> dict:
    """The tracker sometimes follows one physical object under two prompts (e.g. cue_ball and extra_ball on
    the same ball): drop the track with fewer visible frames when two tracks coincide on most shared frames."""
    names = sorted(trk, key=lambda n: -(trk[n]["area"] > 0).sum())
    keep = []
    for n in names:
        dup = False
        for m in keep:
            both = (trk[n]["area"] > 0) & (trk[m]["area"] > 0)
            if both.sum() < 0.5 * max(1, min((trk[n]["area"] > 0).sum(), (trk[m]["area"] > 0).sum())):
                continue
            d = np.linalg.norm(trk[n]["uv"][both] - trk[m]["uv"][both], axis=1)
            r = max(_radius(trk[n]["area"]), _radius(trk[m]["area"]), 1.0)
            if np.median(d) < 0.5 * r:
                dup = True
                break
        if not dup:
            keep.append(n)
    return {n: trk[n] for n in keep}


def drop_parts(trk: dict, frac: float = 0.6) -> dict:
    """Round 18: the tracker sometimes follows a part of an object as a second object (the duck's head next to the
    duck): drop a track whose mask lies mostly (>= frac) inside another, larger track's dilated mask on most shared
    frames. Two overlapping discs of one object would otherwise push each other apart once the physics frees them."""
    import cv2
    names = sorted(trk, key=lambda n: -float(np.median(trk[n]["area"][trk[n]["area"] > 0])) if (trk[n]["area"] > 0).any() else 0.0)
    keep = []
    for n in names:
        part = False
        for m in keep:
            both = np.nonzero((trk[n]["area"] > 0) & (trk[m]["area"] > 0))[0]
            if len(both) < 0.5 * max(1, (trk[n]["area"] > 0).sum()):
                continue
            ins = []
            for t in both[:: max(1, len(both) // 12)]:
                a = trk[n]["mask"][t]
                b = cv2.dilate(trk[m]["mask"][t].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                ins.append((a & b).sum() / max(a.sum(), 1) >= frac)
            # a part moves with its object; a ball merely grabbed by a static launcher track does not
            rel = trk[n]["uv"][both] - trk[m]["uv"][both]
            together = np.median(np.linalg.norm(rel - rel[0], axis=1)) < 0.5 * max(_radius(trk[m]["area"]), 1.0)
            if np.mean(ins) > 0.5 and together:
                part = True
                break
        if not part:
            keep.append(n)
    return {n: trk[n] for n in trk if n in keep}


def load_case(e: dict, video: bool = True) -> dict:
    gt_f = next(O.CACHE.glob(f"{e['scene']}__{e['case_id']}__*.v2.npz"))
    key = gt_f.name.split("__")[-1]
    gt, st = O.tracks(gt_f), O.tracks(O.CACHE / f"{e['scene']}__SRC__{e['source_case_id']}__{key}")
    gt, st = dedupe(gt), dedupe(st)
    t_e = int(e.get("applies_from_frame") or 0)
    pair = O.match(gt, st, f=t_e)
    case = {"e": e, "t_e": t_e, "pair": pair, "src_raw": st, "gt_raw": gt, "W": 1280, "H": 720}
    case["inputs"] = {n: {"uv": _nan_uv(st[n]), "r": _radius(st[n]["area"])} for n in st if (st[n]["area"] > 0).any()}
    case["gt"] = {}
    for g, s in pair.items():
        k = s if s is not None else INS
        if s is not None and s not in case["inputs"]:
            continue
        case["gt"][k] = _nan_uv(gt[g])
    case["T"] = len(next(iter(case["gt"].values())))
    if video:
        src, tgt = E.read(E.EVAL / e["source_video"]), E.read(E.EVAL / e["edited_video"])
        paste, pmask = E.build_paste(src, tgt, t_e)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(pmask.astype(np.uint8))
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n > 1 else 0
        m = lab == big
        case.update(src=src, paste=paste, H=src.shape[1], W=src.shape[2])
        core = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8))  # undo build_paste's 5x5 dilation
        case["inputs"][INS] = {"uv": np.full((case["T"], 2), np.nan, np.float32), "r": float(np.sqrt(core.sum() / np.pi)),
                               "c": cents[big].astype(np.float32), "mask": m, "static": False}
        case["inputs"][INS]["uv"][t_e:] = cents[big]
    return case


def null_prediction(case: dict) -> dict:
    """paste_only in track space: sources as filmed, the inserted object stays where it was put."""
    pred = {k: fill(v["uv"]) for k, v in case["inputs"].items() if k != INS}
    ins = case["inputs"][INS]
    if ins.get("op") == "delete":  # object removed, everything else as filmed
        pred[ins["target"]] = pred[ins["target"]].copy()
        pred[ins["target"]][case["t_e"]:] = np.nan
        pred[INS] = np.full((case["T"], 2), np.nan, np.float32)
    elif ins.get("op") == "force":  # pushed object drifts by the arrow, everything else as filmed
        k, t_e = ins["target"], case["t_e"]
        pred[k] = pred[k].copy()
        pred[k][t_e:] += np.arange(case["T"] - t_e)[:, None] * np.asarray(ins["force"], np.float32)[None]
        pred[INS] = np.full((case["T"], 2), np.nan, np.float32)
    else:
        pred[INS] = np.repeat(ins["c"][None], case["T"], 0)
    return pred


def track_error(pred: dict, case: dict) -> float:
    t_e, errs = case["t_e"], []
    for k, g in case["gt"].items():
        if k not in pred:
            continue
        p, q = pred[k][t_e:case["T"]], g[t_e:]
        ok = ~np.isnan(q[:, 0]) & ~np.isnan(p[:, 0])
        if ok.any():
            errs.append(float(np.linalg.norm(p[ok] - q[ok], axis=1).mean()))
    return float(np.mean(errs)) / case["W"] if errs else float("nan")


def track_pes(pred: dict, case: dict) -> float:
    te, te0 = track_error(pred, case), track_error(null_prediction(case), case)
    return max(-1.0, 1.0 - te / max(te0, 1e-9))


def render(case: dict, pred: dict) -> np.ndarray:
    """Composite source pixels along `pred` over a clean plate of the source (frames < t_e: source)."""
    src, paste, t_e = case["src"], case["paste"], case["t_e"]
    T, H, W, _ = src.shape
    st = case["src_raw"]
    cover = np.zeros((T, H, W), bool)
    k = np.ones((15, 15), np.uint8)
    for n in st:
        for t in range(min(T, len(st[n]["mask"]))):
            if st[n]["area"][t] > 0:
                cover[t] |= cv2.dilate(O.full(st[n]["mask"][t], W, H).astype(np.uint8), k).astype(bool)
    plate = O.clean_plate(src, cover)
    sprites = {}
    for n in pred:
        if n == INS and case["inputs"][INS].get("op"):  # delete / force: nothing inserted
            continue
        if n == INS:
            img, m = paste[t_e], case["inputs"][INS]["mask"]
        else:
            f0 = int(np.argmax(st[n]["area"] > 0))
            img, m = src[f0], O.full(st[n]["mask"][f0], W, H)
        m = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sprites[n] = (img[y0:y1, x0:x1].copy(), m[y0:y1, x0:x1], np.array([xs.mean() - x0, ys.mean() - y0]))
    out = src.copy()
    near = __import__("os").environ.get("TR_SPRITE") == "nearest"
    U = {n: fill(st[n]["uv"]) for n in sprites if n in st} if near else {}
    cache = {}

    def nearest(n, p, t):
        """round 98: the sprite from the source frame where the body is nearest the target position (size and pose
        match the depth there), as the round-79/80 delete proxy does; the first-frame sprite pasted a near-camera
        bowling ball / volleyball at the far end of the lane / room"""
        cand = [q for q in range(min(T, len(st[n]["mask"]))) if st[n]["area"][q] > 0 and not np.isnan(U[n][q, 0])]
        if not cand:
            return sprites[n]
        q = cand[int(np.argmin([np.linalg.norm(U[n][q] - p) + (0.0 if q <= t else 0.5) for q in cand]))]
        if (n, q) not in cache:
            m = cv2.erode(O.full(st[n]["mask"][q], W, H).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                cache[(n, q)] = sprites[n]
            else:
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                cache[(n, q)] = (src[q][y0:y1, x0:x1].copy(), m[y0:y1, x0:x1], np.array([xs.mean() - x0, ys.mean() - y0]))
        return cache[(n, q)]
    for t in range(t_e, min(T, case["T"])):
        fr = plate.copy()
        vis = [n for n in sprites if not np.isnan(pred[n][t, 0])]  # NaN = not visible (e.g. pocketed)
        for n in sorted(vis, key=lambda n: pred[n][t, 1]):
            img, m, c = nearest(n, pred[n][t], t) if near and n in U else sprites[n]
            x0, y0 = int(round(pred[n][t, 0] - c[0])), int(round(pred[n][t, 1] - c[1]))
            h, w = m.shape
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
            if xa >= xb or ya >= yb:
                continue
            mm = m[ya - y0:yb - y0, xa - x0:xb - x0]
            fr[ya:yb, xa:xb][mm] = img[ya - y0:yb - y0, xa - x0:xb - x0][mm]
        out[t] = fr
    return out


def add_cases() -> list[dict]:
    m = json.loads((E.EVAL / "benchmark_manifest.json").read_text())
    return [x for x in m["edits"] if x["edit_kind"] == "ADD"]
