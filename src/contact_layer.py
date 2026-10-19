"""Contact constraint on predicted tracks (round 3, option E): learned dynamics + non-penetration with STATIC
intervention geometry.

Motivation: in the blind real-video review the learned model lost to explicit physics mainly through visible
penetration (damped responses). This layer keeps the learned prediction until an object would enter a static
intervention disc (box / block / post / plank / stroke), then places it on the disc surface, reflects its
velocity with the scene restitution identified from the source (track_physics2d.restitution, default 0.9 on
static obstacles without source contacts), and continues it with the source-identified decay and the same static
discs (it can bounce again). Objects that never touch a static disc are returned unchanged; dynamic insertions
(inserted balls) are not affected, so PCVE ADD results cannot change.
"""
from __future__ import annotations

import numpy as np

import track_physics2d as P
from tracks import INS, fill


def apply(pred: dict, inputs: dict, t_e: int, substeps: int = 8) -> dict:
    ins = inputs[INS]
    if ins.get("op") or not ins.get("static", False):
        return pred
    discs = [(np.array(d[:2], np.float64), float(d[2])) for d in (ins.get("discs") or [(ins["c"][0], ins["c"][1], ins["r"])])]
    T = len(next(iter(pred.values())))
    src = {k: P.smooth(fill(v["uv"][:T])) for k, v in inputs.items() if k != INS}
    radii = {k: max(float(v["r"]), 2.0) for k, v in inputs.items() if k != INS and "r" in v}
    events = P.source_events(src, radii)
    e_rest = P.restitution(src, events)
    d = P.decay_rate(src)
    out = {k: (v.copy() if v is not None else v) for k, v in pred.items()}
    for k in src:
        if k not in pred:
            continue
        p = fill(np.asarray(pred[k], np.float64))
        r = radii[k]
        free, pos, vel = False, None, None
        for t in range(t_e, T):
            if not free:
                hit = None
                for c, rd in discs:
                    dv = p[t] - c
                    dist = float(np.linalg.norm(dv))
                    if dist < r + rd:
                        hit = (c, rd, dv, dist)
                        break
                if hit is None:
                    continue
                c, rd, dv, dist = hit
                nrm = dv / max(dist, 1e-6)
                v_in = p[t] - p[t - 1] if t > 0 else np.zeros(2)
                pos = c + nrm * (r + rd)
                vn = float(np.dot(v_in, nrm))
                vel = v_in - (1 + e_rest) * vn * nrm if vn < 0 else v_in
                free = True
                out[k][t] = pos
                continue
            for _ in range(substeps):
                pos = pos + vel / substeps
                vel = vel * d ** (1 / substeps)
                for c, rd in discs:
                    dv = pos - c
                    dist = float(np.linalg.norm(dv))
                    if dist < r + rd:
                        nrm = dv / max(dist, 1e-6)
                        pos = c + nrm * (r + rd)
                        vn = float(np.dot(vel, nrm))
                        if vn < 0:
                            vel = vel - (1 + e_rest) * vn * nrm
            out[k][t] = pos
    return out
