"""Round 98 check (no new VLM calls; the volleyball 'flies up' at frame 9, curling stones fly apart - not the
model): the F3 harness turns k into k x pixel distance and extrapolates past the end of the source path along the last
image heading (perspective: straight up into the sofa / wall). Alternative geometries for the SAME VLM answers:
  G0  as rendered in V94 (k x arc length, extrapolate past the path end)
  G1  same, but never past the source path's end (clamp at the last observed position)
  G2  time warp: position(t) = source(f + k (t - f)) clamped to the last frame (k = speed factor along the same path)
track-PES per dev / test half, chosen on dev only."""
import json
import sys

import numpy as np

R = "/path/to/project"
sys.path.insert(0, R + "/scripts")
sys.path.insert(0, R + "/src")
import r94  # noqa: E402
import tracks as TR  # noqa: E402


def g1(u, f, k, T):
    out = r94.scaled(u, f, k, T)
    seg = np.linalg.norm(np.diff(u[f:T], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    for t in range(f, T):
        if k * cum[t - f] > cum[-1]:
            out[t] = u[T - 1]
    return out


def g2(u, f, k, T):
    out = u.copy()
    f = int(min(max(f, 0), T - 1))
    for t in range(f, T):
        x = f + k * (t - f)
        a = int(np.floor(min(x, T - 1)))
        b = min(a + 1, T - 1)
        w = min(x, T - 1) - a
        out[t] = u[a] * (1 - w) + u[b] * w
    return out


split = json.load(open(R + "/runs/split_r88.json"))
res = {g: {"dev": [], "test": []} for g in ("G0", "G1", "G2")}
per = {}
for i, e, case in r94.cases():
    f = f"{R}/runs/r94/vlm/{i}/answers.json"
    if not case.get("gt"):
        continue
    try:
        ans = json.load(open(f))
    except FileNotFoundError:
        continue
    b = json.load(open(f"{R}/runs/r94/vlm/{i}/bodies.json"))
    T, t_e = case["T"], case["t_e"]
    plan = r94.plan_of(ans, b["labels"], t_e)
    noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
    t0 = TR.track_error(noedit, case)
    h = "dev" if e["scene"] in split["dev"] else "test"
    for g, fn in (("G0", r94.scaled), ("G1", g1), ("G2", g2)):
        pred = {}
        for n, u in noedit.items():
            u = u.astype(np.float64)
            p = plan.get(n, "unchanged")
            pred[n] = u if p == "unchanged" or np.isnan(u).any() else fn(u, p[0], p[1], T)
        tp = TR.track_error(pred, case)
        if t0 == t0 and tp == tp:
            v = max(-1.0, 1 - tp / max(t0, 1e-9))
            res[g][h].append(v)
            per.setdefault(i, {})[g] = round(v, 2)
for g, v in res.items():
    print(g, "dev", round(float(np.mean(v["dev"])), 3), "test", round(float(np.mean(v["test"])), 3), "n", len(v["dev"]), len(v["test"]))
for i in ("ball_carpet_climb__edit_hard_push", "curling_collision__edit_bouncy_stones", "mahjong_dice__edit_hard_throw_red_die",
          "bowling__edit_light_ball", "ball_carpet_climb__edit_soft_push", "ball_block__edit_slow_ball"):
    print(i, per.get(i))
json.dump(per, open(R + "/runs/r94/geom.json", "w"), indent=1)
