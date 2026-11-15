"""Round 94 diagnostic (before any VLM call): ceiling of the per-object SET plan format "source path until frame f, then
k x the source distance along the same path" (k = 0: stops at f; k = 1: unchanged; k > 1: past the source path's end,
straight on along its last heading, inside the frame). Per SET case, best (f, k) per object against GT (track error is
a mean over objects, so objects are independent); also the best single k with f = t_e (speed-only format) and the
round-85 predictor. Uses GT only to compute the ceiling."""
import json
import sys

import numpy as np

R = "/path/to/project"
sys.path.insert(0, R + "/scripts")
sys.path.insert(0, R + "/src")
import r85  # noqa: E402
import tracks as TR  # noqa: E402

KS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]


def scaled(u, f, k, T):
    """u: (T, 2) filled source track. Same until f, then arc length from f scaled by k along the source polyline."""
    out = u.copy()
    seg = np.linalg.norm(np.diff(u[f:T], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = cum[-1]
    # last heading: direction over the last moving stretch
    head = np.zeros(2)
    for a in range(T - 1, f, -1):
        d = u[a] - u[max(f, a - 6)]
        if np.linalg.norm(d) > 3:
            head = d / np.linalg.norm(d)
            break
    for t in range(f, T):
        s = k * cum[t - f]
        if s <= tot:
            j = int(np.searchsorted(cum, s, side="right") - 1)
            j = min(j, len(cum) - 2) if len(cum) > 1 else 0
            if len(cum) > 1 and cum[j + 1] > cum[j]:
                w = (s - cum[j]) / (cum[j + 1] - cum[j])
                out[t] = u[f + j] * (1 - w) + u[f + j + 1] * w
            else:
                out[t] = u[f + j]
        else:
            out[t] = u[T - 1] + head * (s - tot)
        out[t] = np.clip(out[t], [0, 0], [1279, 719])
    return out


def obj_err(p, g, t_e, T):
    q = g[t_e:T]
    pp = p[t_e:T]
    ok = ~np.isnan(q[:, 0]) & ~np.isnan(pp[:, 0])
    return float(np.linalg.norm(pp[ok] - q[ok], axis=1).mean()) if ok.any() else None


def main():
    split = json.load(open(R + "/runs/split_r88.json"))
    pred85 = json.load(open(R + "/runs/r85/track.json"))
    rows = {}
    for i, e in r85.sets().items():
        case, why = r85.load85(e)
        if case is None or not case.get("gt"):
            continue
        T, t_e = case["T"], case["t_e"]
        fs = sorted(set([t_e] + list(range(t_e, T - 1, 4))))
        best_e, null_e, speed_e = [], [], []
        speed_tab = {}
        for n, g in case["gt"].items():
            if n not in case["inputs"]:
                continue
            u = TR.fill(case["inputs"][n]["uv"]).astype(np.float64)
            e0 = obj_err(u, g, t_e, T)
            if e0 is None:
                continue
            null_e.append(e0)
            b = e0
            for f in fs:
                for k in KS:
                    v = obj_err(scaled(u, f, k, T), g, t_e, T)
                    if v is not None and v < b:
                        b = v
            best_e.append(b)
            for k in KS:
                speed_tab.setdefault(k, []).append(obj_err(scaled(u, t_e, k, T), g, t_e, T))
        if not null_e:
            continue
        t0 = np.mean(null_e)
        sp = min(np.mean(v) for v in speed_tab.values())
        rows[i] = {"half": "dev" if e["scene"] in split["dev"] else "test",
                   "ceiling": max(-1.0, 1 - np.mean(best_e) / max(t0, 1e-9)),
                   "speed_only": max(-1.0, 1 - sp / max(t0, 1e-9)),
                   "pred85": pred85.get(i, {}).get("track_pes")}
    json.dump(rows, open(R + "/runs/r94/oracle.json", "w"), indent=1)
    for h in ("dev", "test"):
        r = [v for v in rows.values() if v["half"] == h]
        print(h, "n", len(r), "ceiling", round(float(np.mean([v["ceiling"] for v in r])), 3),
              "speed-only", round(float(np.mean([v["speed_only"] for v in r])), 3),
              "pred85", round(float(np.mean([v["pred85"] for v in r if v["pred85"] is not None])), 3), flush=True)
    for i, v in sorted(rows.items(), key=lambda x: x[1]["ceiling"]):
        print(f"{v['ceiling']:+.2f} speed {v['speed_only']:+.2f} pred85 {v['pred85'] if v['pred85'] is None else round(v['pred85'], 2)} {i}")


if __name__ == "__main__":
    main()
