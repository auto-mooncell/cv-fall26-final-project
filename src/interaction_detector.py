"""Object-object interaction (contact) detector on 2D object tracks (round 9, 2026-10-21).

Per object pair and frame: is there a physical contact? Trained on simulator contact labels (gen_track_pairs.py
`src_pair` / `tgt_pair`), applied to tracker tracks of rendered or real videos. Appearance-free: the inputs are the two
centroid tracks and radii, so image-plane overlap alone is not enough -- the motion change at contact is the evidence.

Per-frame pair features (lengths divided by r_i + r_j):
  gap = |p_i - p_j| / (r_i + r_j) - 1,  approach speed (relative velocity along the line of centres),
  |v_i|, |v_j|, |a_i|, |a_j| (central differences), cos of the velocity turn of i and of j (t-1 -> t+1).
Model: dilated 1D CNN over time (receptive field ~31 frames) -> per-frame logit. Loss: BCE, positives up-weighted.
Events: runs of positive frames; a predicted event matches a labelled one if their onsets differ by <= 2 frames.
Baseline: gap < g0 and max(|a_i|, |a_j|) > a0 (thresholds grid-searched on training data).

  python src/interaction_detector.py train --data data/tracks_v7 --out runs/interact/v1
  python src/interaction_detector.py eval  --data data/tracks_v7 --ckpt runs/interact/v1/model.pt
  python src/interaction_detector.py real  --ckpt runs/interact/v1/model.pt     (real_eval clips, weak clip labels)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/path/to/project")
NF = 9


def _fill(uv):
    """(T,2) with NaN -> linear fill, ends held."""
    out = uv.astype(np.float64).copy()
    idx = np.arange(len(out))
    ok = ~np.isnan(out[:, 0])
    if ok.sum() == 0:
        return np.zeros_like(out)
    for k in range(2):
        out[:, k] = np.interp(idx, idx[ok], out[ok, k])
    return out


def pair_features(pi, pj, ri, rj):
    """pi, pj: (T,2) pixels (filled); ri, rj radii in px -> (T, NF) float32."""
    s = max(ri + rj, 2.0)
    d = pj - pi
    dist = np.linalg.norm(d, axis=-1)
    gap = dist / s - 1.0
    vi, vj = np.gradient(pi, axis=0) / s, np.gradient(pj, axis=0) / s
    ai, aj = np.gradient(vi, axis=0), np.gradient(vj, axis=0)
    n = d / np.maximum(dist[:, None], 1e-6)
    approach = -((vj - vi) * n).sum(-1)

    def turn(v):
        a, b = np.roll(v, 1, 0), np.roll(v, -1, 0)
        c = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-6)
        c[0] = c[-1] = 1.0
        return c

    f = np.stack([np.clip(gap, -1, 5), approach, np.linalg.norm(vi, axis=-1), np.linalg.norm(vj, axis=-1),
                  np.linalg.norm(ai, axis=-1) * 10, np.linalg.norm(aj, axis=-1) * 10, turn(vi), turn(vj),
                  (gap < 0.5).astype(np.float64)], -1)
    return np.nan_to_num(f).astype(np.float32)


class Net(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.inp = nn.Conv1d(NF, d, 1)
        self.blocks = nn.ModuleList([nn.Conv1d(d, d, 3, padding=k, dilation=k) for k in (1, 2, 4, 8, 1)])
        self.out = nn.Conv1d(d, 1, 1)

    def forward(self, x):  # x (B, T, NF) -> (B, T) logits
        h = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            h = h + F.gelu(b(h))
        return self.out(h)[:, 0]


def build(z, which="src", noise=0.0, drop=0.0, rng=None, max_samples=None):
    """All valid object pairs of a tracks npz -> features (P,T,NF), labels (P,T) bool."""
    uvk, prk = ("src_uv", "src_pair") if which == "src" else ("tgt_uv", "tgt_pair")
    uv, pr, r, om = z[uvk], z[prk], z["r_px"], z["obj_mask"]
    S = len(om) if max_samples is None else min(len(om), max_samples)
    X, Y = [], []
    for s in range(S):
        ok = np.nonzero(om[s])[0]
        tr = {}
        for i in ok:
            u = uv[s, i].astype(np.float64)
            if noise and rng is not None:
                u = u + rng.normal(0, rng.uniform(0, noise), u.shape)
                u[rng.random(len(u)) < drop] = np.nan
            tr[i] = _fill(u)
        for a in range(len(ok)):
            for b in range(a + 1, len(ok)):
                i, j = ok[a], ok[b]
                X.append(pair_features(tr[i], tr[j], float(r[s, i]), float(r[s, j])))
                Y.append(pr[s, i, j])
    return np.stack(X), np.stack(Y)


def events(m):
    """Bool (T,) -> list of (onset, end) runs."""
    out, t, T = [], 0, len(m)
    while t < T:
        if m[t]:
            e = t
            while e + 1 < T and m[e + 1]:
                e += 1
            out.append((t, e))
            t = e + 1
        else:
            t += 1
    return out


def impulsive(m, X, dv_min=0.08, merge=3):
    """Round 9b: keep only contact runs with a momentum exchange -- the larger speed change of the two objects across
    the run (from 3 frames before to 3 frames after, in units of (r_i + r_j) / frame) must exceed dv_min -- and merge
    runs separated by <= merge frames. Resting / sliding contacts without a velocity change carry no causal effect."""
    out = np.zeros_like(m)
    T = m.shape[-1]
    for k in range(len(m)):
        runs = events(m[k])
        merged = []
        for r in runs:
            if merged and r[0] - merged[-1][1] <= merge:
                merged[-1] = (merged[-1][0], r[1])
            else:
                merged.append(r)
        for (o, e) in merged:
            a_, b_ = max(o - 3, 0), min(e + 3, T - 1)
            dvi = abs(X[k, b_, 2] - X[k, a_, 2]) + (1 - X[k, max(o, 1), 6]) * X[k, a_, 2]  # speed change + turn of i
            dvj = abs(X[k, b_, 3] - X[k, a_, 3]) + (1 - X[k, max(o, 1), 7]) * X[k, a_, 3]
            if max(dvi, dvj) > dv_min:
                out[k, o:e + 1] = True
    return out


def event_scores(pred, lab, tol=2):
    tp = fp = fn = 0
    errs = []
    for p, l in zip(pred, lab):
        pe, le = events(p), events(l)
        used = set()
        for (lo, _) in le:
            best = min(((abs(po - lo), k) for k, (po, _) in enumerate(pe) if k not in used), default=None)
            if best is not None and best[0] <= tol:
                used.add(best[1]); tp += 1; errs.append(best[0])
            else:
                fn += 1
        fp += len(pe) - len(used)
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3),
            "onset_err": round(float(np.mean(errs)), 2) if errs else None, "events": tp + fn}


def baseline(X, g0, a0):
    gap, acc = X[..., 0], np.maximum(X[..., 4], X[..., 5])
    near = gap < g0
    jolt = acc > a0
    jolt = jolt | np.roll(jolt, 1, -1) | np.roll(jolt, -1, -1)
    return near & jolt


def load_split(d, **kw):
    Xs, Ys = [], []
    for f in sorted(Path(d).glob("shard_*.npz")):
        z = np.load(f)
        for which in ("src", "tgt"):
            X, Y = build(z, which, **kw)
            Xs.append(X); Ys.append(Y)
    return np.concatenate(Xs), np.concatenate(Ys)


def train(a):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xc, Yc = load_split(a.data / "train")
    Xn, Yn = load_split(a.data / "train", noise=2.0, drop=0.05, rng=rng)
    X, Y = np.concatenate([Xc, Xn]), np.concatenate([Yc, Yn])
    print("pairs", len(X), "positive frames", float(Y.mean()), flush=True)
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    pw = torch.tensor(float((1 - Y.mean()) / max(Y.mean(), 1e-6)) ** 0.5, device=dev)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y.astype(np.float32))
    n, bs = len(Xt), 512
    for ep in range(a.epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for k in range(0, n, bs):
            idx = perm[k:k + bs]
            loss = F.binary_cross_entropy_with_logits(net(Xt[idx].to(dev)), Yt[idx].to(dev), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        print({"epoch": ep + 1, "loss": round(tot / n, 4)}, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), a.out / "model.pt")
    # baseline thresholds on the clean training pairs (subsample)
    sub = np.random.default_rng(1).choice(len(Xc), min(len(Xc), 20000), replace=False)
    best = max(((event_scores(baseline(Xc[sub], g0, a0), Yc[sub])["f1"], g0, a0)
                for g0 in (0.05, 0.1, 0.2, 0.35, 0.5) for a0 in (0.02, 0.05, 0.1, 0.2, 0.4)))
    (a.out / "baseline.json").write_text(json.dumps({"g0": best[1], "a0": best[2], "train_f1": best[0]}))
    print("baseline thresholds", best, flush=True)


@torch.no_grad()
def predict(net, X, dev, thr=0.5):
    out = []
    for k in range(0, len(X), 2048):
        out.append(torch.sigmoid(net(torch.from_numpy(X[k:k + 2048]).to(dev))).cpu().numpy())
    return np.concatenate(out) > thr


def evaluate(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net().to(dev); net.load_state_dict(torch.load(a.ckpt, map_location=dev)); net.eval()
    bl = json.loads((a.ckpt.parent / "baseline.json").read_text())
    rng = np.random.default_rng(7)
    rows = {}
    for name, kw in (("clean", {}), ("noise 1px", {"noise": 1.0, "drop": 0.03, "rng": rng}),
                     ("noise 2px", {"noise": 2.0, "drop": 0.05, "rng": rng})):
        X, Y = load_split(a.data / "val", **kw)
        rows[name] = {"learned": event_scores(predict(net, X, dev), Y), "baseline": event_scores(baseline(X, bl["g0"], bl["a0"]), Y),
                      "overlap_only": event_scores(X[..., 0] < 0.1, Y)}
        if getattr(a, "impulsive", False):  # 9b: impulsive events only (labels from clean tracks, predictions from the noisy ones)
            Xc, _ = load_split(a.data / "val")
            Yi = impulsive(Y, Xc)
            rows[name].update({"learned_imp": event_scores(impulsive(predict(net, X, dev), X), Yi),
                               "baseline_imp": event_scores(impulsive(baseline(X, bl["g0"], bl["a0"]), X), Yi),
                               "overlap_imp": event_scores(impulsive(X[..., 0] < 0.1, X), Yi)})
        print(name, json.dumps(rows[name]), flush=True)
    (a.ckpt.parent / ("eval_val_imp.json" if getattr(a, "impulsive", False) else "eval_val.json")).write_text(json.dumps(rows, indent=1))


def real(a):
    """Real clips: detected contact events per clip; clip names give weak labels (hits / collide / train vs nothing / pass)."""
    sys.path.insert(0, str(ROOT / "src"))
    import oracle_sprites as O
    import tracks as TR
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net().to(dev); net.load_state_dict(torch.load(a.ckpt, map_location=dev)); net.eval()
    bl = json.loads((a.ckpt.parent / "baseline.json").read_text())
    real_dir = ROOT / "data/real_eval"
    m = json.loads((real_dir / "manifest.json").read_text())
    clips = m["clips"] if isinstance(m, dict) else m
    rows = []
    for c in clips:
        tf = real_dir / "tracks" / f"{c['id']}.npz"
        if not tf.exists():
            continue
        raw = TR.dedupe(O.tracks(tf))
        raw = {n: d for n, d in raw.items() if (d["area"] > 0).sum() >= 10}
        names = list(raw)
        fps = float(c["fps"])
        X, P = [], []
        for x in range(len(names)):
            for y in range(x + 1, len(names)):
                di, dj = raw[names[x]], raw[names[y]]
                ui, uj = di["uv"].astype(np.float64).copy(), dj["uv"].astype(np.float64).copy()
                ui[di["area"] <= 0] = np.nan; uj[dj["area"] <= 0] = np.nan
                both = (di["area"] > 0) & (dj["area"] > 0)
                if both.sum() < 5:
                    continue
                idx = np.round(np.arange(0, len(ui), fps / 24)).astype(int)  # 24 fps like training
                idx = idx[idx < len(ui)]
                f = pair_features(_fill(ui[idx]), _fill(uj[idx]), TR._radius(di["area"]), TR._radius(dj["area"]))
                f[~both[idx]] = 0
                X.append(f); P.append((names[x], names[y], both[idx]))
        if not X:
            continue
        X = np.stack(X)
        pl = predict(net, X, dev)
        pb = baseline(X, bl["g0"], bl["a0"])
        if getattr(a, "impulsive", False):
            pl, pb = impulsive(pl, X), impulsive(pb, X)
        ev_l = [(P[k][0], P[k][1], [round(o / 24, 2) for o, _ in events(pl[k] & P[k][2])]) for k in range(len(P))]
        ev_b = [(P[k][0], P[k][1], [round(o / 24, 2) for o, _ in events(pb[k] & P[k][2])]) for k in range(len(P))]
        cid = c["id"]
        weak = "contact" if any(w in cid for w in ("hits_duck", "collide", "train", "carom", "roll_in_box")) else \
               "no_contact" if any(w in cid for w in ("hits_nothing", "pass")) else "unknown"
        rows.append({"clip": cid, "weak_label": weak, "learned": [e for e in ev_l if e[2]], "baseline": [e for e in ev_b if e[2]]})
        print(cid, weak, "| learned", rows[-1]["learned"], "| baseline", rows[-1]["baseline"], flush=True)
    for meth in ("learned", "baseline"):
        for lab in ("contact", "no_contact"):
            s = [r for r in rows if r["weak_label"] == lab]
            if s:
                print(f"{meth:8s} {lab:10s} clips {len(s)}: with any detected contact {sum(bool(r[meth]) for r in s)}", flush=True)
    (a.ckpt.parent / ("real_clips_imp.json" if getattr(a, "impulsive", False) else "real_clips.json")).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "real"])
    ap.add_argument("--data", type=Path, default=ROOT / "data/tracks_v7")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/interact/v1")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs/interact/v1/model.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--impulsive", action="store_true", help="9b: score impulsive (momentum-exchanging) contact events only")
    a = ap.parse_args()
    {"train": train, "eval": evaluate, "real": real}[a.cmd](a)
