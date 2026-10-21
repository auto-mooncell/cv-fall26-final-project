"""Round 9 step 2: interaction-graph "undo" on predicted counterfactual tracks.

Rule (mechanics acts through contact): if an impulsive contact (i, j, t) of the SOURCE video no longer happens in the
predicted counterfactual (no impulsive contact between i and j within +-4 frames of t in the predicted tracks), then any
object whose predicted motion after t still copies its source post-contact motion while the cause is gone is reverted:
from t on it continues its pre-contact velocity with the source-identified decay (track_physics2d.decay_rate).
"Copies its source reaction": mean |pred - source| over [t, t + 8] below 0.3 r.
Contacts are detected with the learned detector (src/interaction_detector.py, impulsive events) on the source tracks and
on the predicted tracks.

Evaluation on tracks_v7 val (ADD samples): (a) undo subset -- objects hit in the source but not in the GT
counterfactual (as scripts/diag_undo_jitter.py): share that reproduces the source reaction, end error in r; (b) all
objects after t_e: mean track error (px) and track-PES vs source copy, to check that the rule does not hurt elsewhere.
For D4g seed 0 and physics2d, each with and without the rule.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

R = Path("/path/to/project")
sys.path.insert(0, str(R / "src"))
sys.path.insert(0, str(R / "scripts"))
import interaction_detector as ID  # noqa: E402
import track_model as M  # noqa: E402
import track_physics2d as P  # noqa: E402
from tracks import INS, fill  # noqa: E402


def detect(net, tracks, radii, dev):
    """tracks: name -> (T,2); radii: name -> r -> list of impulsive events (a, b, onset frame)."""
    names = list(tracks)
    X, pairs = [], []
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a, b = names[x], names[y]
            X.append(ID.pair_features(tracks[a], tracks[b], radii[a], radii[b])); pairs.append((a, b))
    if not X:
        return []
    X = np.stack(X)
    m = ID.impulsive(ID.predict(net, X, dev), X)
    return [(pairs[k][0], pairs[k][1], o) for k in range(len(pairs)) for (o, _) in ID.events(m[k])]


def still_close(pred, radii, a, b, t, win=4, gap_max=0.25):
    """2b: the contact still happens if the predicted centres come within (1 + gap_max) (r_a + r_b) near t."""
    T = len(pred[a])
    lo, hi = max(t - win, 0), min(t + win + 1, T)
    d = np.linalg.norm(pred[a][lo:hi] - pred[b][lo:hi], axis=-1) / max(radii[a] + radii[b], 2.0) - 1.0
    return bool((d < gap_max).any())


def undo(pred, src, radii, ev_src, ev_pred, t_e, decay, win=4, follow=8, geometric=False):
    out = {k: np.array(v, np.float64, copy=True) for k, v in pred.items()}
    T = len(next(iter(src.values())))
    still = {(min(a, b), max(a, b), t) for a, b, t in ev_pred}
    changed = []
    for a, b, t in sorted(ev_src, key=lambda e: e[2]):
        if t < t_e + 1 or t > T - 3:
            continue
        key = (min(a, b), max(a, b))
        if geometric:
            if still_close(out, radii, a, b, t, win):
                continue  # 2b: the contact still happens (proximity in the prediction)
        elif any(k[0] == key[0] and k[1] == key[1] and abs(k[2] - t) <= win for k in still):
            continue  # the contact still happens
        for o in (a, b):
            r = max(radii[o], 2.0)
            hi = min(t + follow, T)
            if np.mean(np.linalg.norm(out[o][t:hi] - src[o][t:hi], axis=-1)) < 0.3 * r:  # copies the source reaction
                v = out[o][t - 1] - out[o][t - 2] if t >= 2 else np.zeros(2)
                p = out[o][t - 1].copy()
                for s in range(t, T):
                    v = v * decay
                    p = p + v
                    out[o][s] = p
                changed.append((o, t))
    return out, changed


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    det = ID.Net().to(dev); det.load_state_dict(torch.load(R / "runs/interact/v1/model.pt", map_location=dev)); det.eval()
    net = M.load(R / "runs/track_model/d4g_s0/model.pt")
    z = np.load(R / "data/tracks_v7/val/shard_000.npz")
    stats = {k: {"undo": [], "all_err": [], "all_null": []} for k in ("d4g", "d4g+undo", "d4g+undo_geo", "physics2d", "physics2d+undo", "physics2d+undo_geo")}
    n_changed = {"d4g": 0, "physics2d": 0}
    for s in range(len(z["t_e"])):
        if "op" in z.files and int(z["op"][s]):
            continue
        t_e = int(z["t_e"][s])
        ok = np.nonzero(z["obj_mask"][s])[0]
        if len(ok) < 2:
            continue
        inputs = {f"obj{i}": {"uv": z["src_uv"][s, i].copy(), "r": float(z["r_px"][s, i])} for i in ok}
        discs = [tuple(map(float, q)) for q, m in zip(z["discs"][s], z["disc_mask"][s]) if m]
        c = np.mean(np.array(discs)[:, :2], 0).astype(np.float32)
        inputs[INS] = {"uv": np.full((96, 2), np.nan, np.float32), "c": c, "r": max(q[2] for q in discs),
                       "static": bool(z["static"][s]), "discs": discs}
        src = {k: fill(np.asarray(v["uv"], np.float64)) for k, v in inputs.items() if k != INS}
        radii = {k: float(v["r"]) for k, v in inputs.items() if k != INS}
        decay = P.decay_rate({k: P.smooth(v) for k, v in src.items()})
        ev_src = detect(det, src, radii, dev)
        preds = {"d4g": M.predict(net, inputs, t_e, 96, 1280, 720), "physics2d": P.predict(inputs, t_e, 96)}
        for name, pr in preds.items():
            pr = {k: fill(np.asarray(pr[k], np.float64)) for k in src}
            ev_pred = detect(det, pr, radii, dev)
            pu, ch = undo(pr, src, radii, ev_src, ev_pred, t_e, decay)
            pg, chg = undo(pr, src, radii, ev_src, ev_pred, t_e, decay, geometric=True)
            n_changed[name] += len(ch); n_changed[name + "_geo"] = n_changed.get(name + "_geo", 0) + len(chg)
            for tag, pp in ((name, pr), (name + "+undo", pu), (name + "+undo_geo", pg)):
                for i in ok:
                    k = f"obj{i}"
                    gt, sr, r = z["tgt_uv"][s, i], z["src_uv"][s, i], max(float(z["r_px"][s, i]), 2.0)
                    if np.isnan(gt[[t_e, -1]]).any() or np.isnan(sr[[t_e, -1]]).any():
                        continue
                    m = ~np.isnan(gt[t_e:, 0])
                    stats[tag]["all_err"].append(float(np.linalg.norm(pp[k][t_e:][m] - gt[t_e:][m], axis=-1).mean()))
                    stats[tag]["all_null"].append(float(np.linalg.norm(sr[t_e:][m] - gt[t_e:][m], axis=-1).mean()))
                    if np.linalg.norm(sr[-1] - sr[t_e]) > r and np.linalg.norm(gt[-1] - gt[t_e]) < 0.3 * r:
                        pe = pp[k][-1]
                        stats[tag]["undo"].append((np.linalg.norm(pe - sr[-1]) < np.linalg.norm(pe - gt[-1]), np.linalg.norm(pe - gt[-1]) / r))
    print("objects reverted by the rule:", n_changed, flush=True)
    for tag, st in stats.items():
        u = st["undo"]
        err, null = np.array(st["all_err"]), np.array(st["all_null"])
        print(f"{tag:16s} undo subset n={len(u)}: reproduces source {np.mean([x[0] for x in u]):.2f}, end err {np.mean([x[1] for x in u]):.2f} r | "
              f"all objects n={len(err)}: mean err {err.mean():.2f} px, track-PES {1 - np.nansum(err) / np.nansum(null):+.3f}", flush=True)


if __name__ == "__main__":
    main()
