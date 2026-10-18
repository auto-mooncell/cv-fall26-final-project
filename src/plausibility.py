"""GT-free plausibility of predicted counterfactual tracks (pre-registered in EXPERIMENTS.md, 2026-10-18).

Version 2 (the one allowed revision, after v1 failed validation on PCVE: per-frame penetration was too
lenient, any departure counted as a response, and objects hit by the moving inserted ball were wrongly
expected to stay put).

Intervention = discs (x, y, r) at t_e; static ones stay put, a dynamic one (inserted ball) moves with the
predicted INS track. For frames >= t_e:
  affected A    objects whose SOURCE track enters an initial disc (distance < r_disc + 0.5 r_obj)
  penetration   fraction of A whose PREDICTED centre is inside that bound of the (moving) disc for >= 2 frames
  response      fraction of A whose prediction departs from the source by > r_obj after first source contact,
                and not before the source comes within 1.5 (r_disc + r_obj) of the disc (causality)
  energy        fraction of moving predicted tracks (objects and a dynamic INS) whose peak speed after t_e is
                <= 1.15 x the peak source speed in the clip + 1 px/frame (no spontaneous energy gain)
  preservation  objects far (> 3 (r_disc + r_obj)) from the intervention, from every A object's prediction and
                from the predicted INS track: fraction whose prediction stays within 0.5 r_obj of the source
  plausibility  mean of (1 - penetration, response, energy, preservation) over the terms that are defined
"""
from __future__ import annotations

import numpy as np

from tracks import INS, fill


def discs_of(inputs: dict) -> tuple[np.ndarray, bool]:
    ins = inputs[INS]
    d = np.array(ins["discs"], np.float64) if "discs" in ins else np.array([[ins["c"][0], ins["c"][1], ins["r"]]], np.float64)
    return d, bool(ins.get("static", False))


def _speed(track: np.ndarray) -> np.ndarray:
    v = np.linalg.norm(np.diff(track, axis=0), axis=1)
    k = np.ones(3) / 3  # light smoothing against tracker jitter
    return np.convolve(np.pad(v, 1, mode="edge"), k, mode="valid")


def score(pred: dict, inputs: dict, t_e: int) -> dict:
    discs, static = discs_of(inputs)
    T = len(next(iter(pred.values())))
    names = [k for k in inputs if k != INS and k in pred]
    src = {k: fill(inputs[k]["uv"][:T]).astype(np.float64) for k in names}
    prd = {k: fill(np.asarray(pred[k], np.float64))[:T] for k in names}
    r = {k: max(float(inputs[k]["r"]), 2.0) for k in names}
    ins_tr = None
    if not static and INS in pred:
        ins_tr = fill(np.asarray(pred[INS], np.float64))[:T]
    shift = np.zeros((T, 2)) if ins_tr is None else ins_tr - ins_tr[t_e]
    shift[:t_e] = 0

    def dist_to_discs(track, moving):
        return np.min([np.linalg.norm(track - (np.array([x, y])[None] + (shift if moving else 0)), axis=1) - rd
                       for x, y, rd in discs], axis=0)

    A, pen, resp = [], 0, 0
    for k in names:
        d_src = dist_to_discs(src[k], moving=False)
        hit = d_src < 0.5 * r[k]
        hit[:t_e] = False
        if not hit.any():
            continue
        A.append(k)
        t_c = int(np.argmax(hit))
        d_pred = dist_to_discs(prd[k], moving=True)
        inside = d_pred < 0.5 * r[k]
        inside[:t_e] = False
        pen += int(inside.sum() >= 2)
        dev = np.linalg.norm(prd[k] - src[k], axis=1)
        near = d_src < 1.5 * (np.max(discs[:, 2]) + r[k])
        near[:t_e] = False
        t_near = int(np.argmax(near)) if near.any() else t_c
        early = dev[t_e:t_near].max() > r[k] if t_near > t_e else False
        resp += int(dev[t_c:].max() > r[k] and not early)
    vmax_src = max(_speed(src[k]).max() for k in names) if names else 0.0
    moving = [prd[k] for k in names] + ([ins_tr] if ins_tr is not None else [])
    energy_ok = [float(_speed(tr)[t_e:].max() <= 1.15 * vmax_src + 1.0) for tr in moving]
    far, kept = 0, 0
    for k in names:
        if k in A:
            continue
        if dist_to_discs(src[k], moving=False)[t_e:].min() <= 3 * (np.max(discs[:, 2]) + r[k]):
            continue
        others = [prd[a] for a in A] + ([ins_tr] if ins_tr is not None else [])
        if any(np.linalg.norm(src[k][t_e:] - o[t_e:], axis=1).min() <= 3 * (2 * r[k] + np.max(discs[:, 2])) for o in others):
            continue
        far += 1
        kept += int(np.linalg.norm(prd[k][t_e:] - src[k][t_e:], axis=1).max() <= 0.5 * r[k])
    res = {"n_affected": len(A), "n_far": far,
           "penetration": pen / len(A) if A else float("nan"),
           "response": resp / len(A) if A else float("nan"),
           "energy": float(np.mean(energy_ok)) if energy_ok else float("nan"),
           "preservation": kept / far if far else float("nan")}
    terms = [1 - res["penetration"], res["response"], res["energy"], res["preservation"]]
    terms = [x for x in terms if not np.isnan(x)]
    res["plausibility"] = float(np.mean(terms)) if terms else float("nan")
    return res
