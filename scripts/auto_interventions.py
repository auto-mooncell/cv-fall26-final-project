"""Round 19: place interventions automatically from the tracks of a real-eval set (real_eval_v2).

For each moving ball-shaped track (travel > 4 r, at most 2 per clip): t_e = first frame after it has moved 1.5 r at > 0.5 px/frame;
the obstacle sits on its future path max(3.5 r, 10 frames of travel) ahead (or at 60% of the way to its first original contact with another
object, if that comes sooner and is >= 2.2 r away), clear of every other object at t_e. Three alternatives per mover:
a box (side 2.2 r), a plank at 60 deg to the motion (length 5 r), and a resting ball (radius r). Writes
manifest.json interventions in the format of data/real_eval (native frames, clip pixels).
usage: CR_REAL=data/real_eval_v2 CR_TRACKS=tracks_v3 python scripts/auto_interventions.py"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/path/to/project")
sys.path.insert(0, str(ROOT / "src"))
import oracle_sprites as O  # noqa: E402
import tracks as TR  # noqa: E402

REAL = ROOT / os.environ.get("CR_REAL", "data/real_eval_v2")
TRK = os.environ.get("CR_TRACKS", "tracks_v3")
MAX_LEAD = 45  # native frames between insertion and impact (renders cover ~96 frames at 24 fps from t_e - 8)


def ball_like(d: dict) -> bool:
    """The tracker also follows cues, hands and people; interventions target ball-shaped tracks only."""
    asp = []
    for t in np.nonzero(d["area"] > 0)[0][::3]:
        ys, xs = np.nonzero(d["mask"][t])
        if len(xs):
            asp.append((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))
    return bool(asp) and 0.6 <= float(np.median(asp)) <= 1.6


def place(raw: dict, m: str):
    d = raw[m]
    ok = np.nonzero(d["area"] > 0)[0]
    uv = d["uv"].astype(np.float64).copy()
    uv[d["area"] <= 0] = np.nan
    uv = TR.fill(uv.astype(np.float32)).astype(np.float64)
    r = TR._radius(d["area"])
    t0 = ok[0]
    sp = np.r_[0, np.linalg.norm(np.diff(uv, axis=0), axis=1)]
    t_e = next((t for t in ok if t >= t0 + 3 and np.linalg.norm(uv[t] - uv[t0]) >= 1.5 * r and sp[t] > 0.5), None)
    if t_e is None:
        return None
    others = {n: (TR.fill(np.where((o["area"] > 0)[:, None], o["uv"], np.nan).astype(np.float32)), TR._radius(o["area"]))
              for n, o in raw.items() if n != m}
    t_c = next((t for t in range(t_e + 1, ok[-1] + 1) if any(np.linalg.norm(uv[t] - ou[t]) < 1.2 * (r + orr) for ou, orr in others.values())), None)
    dist = np.linalg.norm(uv - uv[t_e], axis=1)
    # ~10 frames of travel so the obstacle is seen before the impact, but inside the path the object actually covers
    want = max(3.5 * r, min(10 * float(sp[t_e]), 0.7 * float(np.nanmax(dist[t_e:ok[-1] + 1]))))
    if t_c is not None and dist[t_c] < want / 0.6:
        want = 0.6 * dist[t_c]
        if want < 2.2 * r:
            return None
    k = next((t for t in range(t_e + 1, ok[-1] + 1) if dist[t] >= want), None)
    if k is None or k - t_e > MAX_LEAD:  # the impact must happen inside the rendered window
        return None
    c = uv[k]
    if any(np.linalg.norm(c - ou[t_e]) < orr + 1.2 * r + 4 for ou, orr in others.values()):
        return None
    v = uv[min(k + 1, len(uv) - 1)] - uv[max(k - 1, 0)]
    ang = float(np.degrees(np.arctan2(v[1], v[0])))
    return t_e, k, c, r, ang


def main():
    mf = REAL / "manifest.json"
    man = json.loads(mf.read_text())
    for c in man["clips"]:
        tf = REAL / TRK / f"{c['id']}.npz"
        if not tf.exists():
            continue
        raw = TR.drop_parts(TR.dedupe(O.tracks(tf)))
        raw = {n: d for n, d in raw.items() if (d["area"] > 0).sum() >= 10}
        movers = sorted([n for n, d in raw.items()
                         if np.ptp(d["uv"][d["area"] > 0], axis=0).max() > 4 * TR._radius(d["area"]) and ball_like(d)],
                        key=lambda n: -(raw[n]["area"] > 0).sum())[:2]
        ivs = []
        for m in movers:
            p = place(raw, m)
            if p is None:
                continue
            t_e, k, cpos, r, ang = p
            x, y = round(float(cpos[0]), 1), round(float(cpos[1]), 1)
            base = {"t_e": int(t_e), "t_contact_est": int(k), "target_object": m, "auto": True}
            ivs.append({**base, "type": "box", "position_xy": [x, y], "size": {"w": round(2.2 * r, 1), "h": round(2.2 * r, 1)},
                        "expected_consequence": f"{m} hits the box and stops or rebounds instead of continuing along its filmed path"})
            ivs.append({**base, "type": "plank", "position_xy": [x, y],
                        "size": {"length": round(5 * r, 1), "thickness": round(max(0.4 * r, 8), 1), "angle_deg": round(ang + 60, 1)},
                        "expected_consequence": f"{m} glances off the plank and is deflected sideways"})
            ivs.append({**base, "type": "ball", "position_xy": [x, y], "size": {"radius": round(r, 1)},
                        "expected_consequence": f"{m} hits the resting ball, slows down, and the ball rolls on in its direction"})
        c["interventions"] = ivs
        print(c["id"], "movers", movers, "interventions", len(ivs), [(i["type"], i["t_e"], i["t_contact_est"]) for i in ivs[::3]], flush=True)
    mf.write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
