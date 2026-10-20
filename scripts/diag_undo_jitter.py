"""Learned-model diagnostics after the round-6 real-clip review (2026-10-21). No training.

(1) Undo: on tracks_v6 val (all ADD kinds), objects that the SOURCE hits after t_e (they move > 1 r from their t_e
    position) but that stay put in the counterfactual GT (end displacement < 0.3 r): does the model cancel the source
    reaction? Reports the share of such objects whose predicted end position is closer to the source end than to the GT
    end ("reproduces the source reaction"), and the mean end error in r, per model.
(2) Jitter: frame-to-frame roughness of the predicted correction r(t) = pred(t) - source(t) after t_e, mean |r(t+1) -
    2 r(t) + r(t-1)| in px, for objects the prediction barely moves (max |r| < 4 px: the ones the renderer toggles between
    original pixels and sprite) and for all objects; and how often |r| crosses the renderer's 1.5 px switch. On real clips
    (data/real_eval, the review pairs) and on synthetic val (inputs with tracker-like noise, sigma 1 px).
Usage: diag_undo_jitter.py NAME=CKPT ...   (physics2d is always added)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "src"))
sys.path.insert(0, str(R / "scripts"))
import eval_pcve_paste as E  # noqa: E402
import eval_real as ER  # noqa: E402
import oracle_sprites as O  # noqa: E402
import track_model as M  # noqa: E402
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402
from tracks import INS, fill  # noqa: E402


def syn_inputs(z, s, noise=0.0, rng=None):
    ok = np.nonzero(z["obj_mask"][s])[0]
    inputs = {}
    for i in ok:
        uv = z["src_uv"][s, i].copy()
        if noise:
            uv = uv + rng.normal(0, noise, uv.shape)
        inputs[f"obj{i}"] = {"uv": uv, "r": float(z["r_px"][s, i])}
    discs = [tuple(map(float, q)) for q, m in zip(z["discs"][s], z["disc_mask"][s]) if m]
    c = np.mean(np.array(discs)[:, :2], 0).astype(np.float32)
    inputs[INS] = {"uv": np.full((96, 2), np.nan, np.float32), "c": c, "r": max(q[2] for q in discs),
                   "static": bool(z["static"][s]), "discs": discs}
    return inputs, ok


def rough(pred, src, t_e):
    r = fill(np.asarray(pred, np.float64))[t_e:] - fill(np.asarray(src, np.float64))[t_e:]
    if len(r) < 3:
        return None
    j = float(np.linalg.norm(r[2:] - 2 * r[1:-1] + r[:-2], axis=-1).mean())
    mag = np.linalg.norm(r, axis=-1)
    cross = int(np.sum(np.diff((mag > 1.5).astype(int)) != 0))
    return j, float(mag.max()), cross


def summarise_jitter(tag, rows):
    for name in rows:
        a = rows[name]
        small = [x for x in a if x[1] < 4.0]
        print(f"{tag:10s} {name:10s} all n={len(a):4d} roughness {np.mean([x[0] for x in a]):.2f} px | barely-moved n={len(small):4d} "
              f"roughness {np.mean([x[0] for x in small]) if small else float('nan'):.2f} px, 1.5px-switch crossings / object "
              f"{np.mean([x[2] for x in small]) if small else float('nan'):.1f}", flush=True)


def main():
    nets = {a.split("=", 1)[0]: M.load(Path(a.split("=", 1)[1])) for a in sys.argv[1:]}
    names = list(nets) + ["physics2d"]
    z = np.load(R / "data/tracks_v6/val/shard_000.npz")
    rng = np.random.default_rng(0)
    undo = {n: [] for n in names}
    jit_syn = {n: [] for n in names}
    for s in range(2000):
        if int(z["op"][s]) if "op" in z.files else 0:
            continue
        inputs, ok = syn_inputs(z, s)
        t_e = int(z["t_e"][s])
        preds = {n: M.predict(net, inputs, t_e, 96, 1280, 720) for n, net in nets.items()}
        preds["physics2d"] = P.predict(inputs, t_e, 96)
        for i in ok:
            src, gt, r = z["src_uv"][s, i], z["tgt_uv"][s, i], max(float(z["r_px"][s, i]), 2.0)
            if np.isnan(src[[t_e, -1]]).any() or np.isnan(gt[[t_e, -1]]).any():
                continue
            src_moves = np.linalg.norm(src[-1] - src[t_e]) > r
            gt_stays = np.linalg.norm(gt[-1] - gt[t_e]) < 0.3 * r
            if src_moves and gt_stays:
                for n, p in preds.items():
                    pe = fill(np.asarray(p[f"obj{i}"], np.float64))[-1]
                    undo[n].append((np.linalg.norm(pe - src[-1]) < np.linalg.norm(pe - gt[-1]), np.linalg.norm(pe - gt[-1]) / r,
                                    np.linalg.norm(src[-1] - gt[-1]) / r))
        if s < 600:  # jitter on synthetic inputs with tracker-like noise
            ninp, _ = syn_inputs(z, s, noise=1.0, rng=rng)
            npred = {n: M.predict(net, ninp, t_e, 96, 1280, 720) for n, net in nets.items()}
            npred["physics2d"] = P.predict(ninp, t_e, 96)
            for i in ok:
                for n, p in npred.items():
                    x = rough(p[f"obj{i}"], ninp[f"obj{i}"]["uv"], t_e)
                    if x:
                        jit_syn[n].append(x)
    print("== undo: objects hit in the source but not in the counterfactual (tracks_v6 val, first 2000 samples)")
    for n in names:
        a = undo[n]
        print(f"{n:10s} n={len(a)} reproduces the source reaction {np.mean([x[0] for x in a]):.2f} | end error {np.mean([x[1] for x in a]):.2f} r "
              f"(null = source: {np.mean([x[2] for x in a]):.2f} r)", flush=True)
    print("== jitter (roughness of the predicted correction)")
    summarise_jitter("synthetic", jit_syn)
    m = json.loads((ER.REAL / "manifest.json").read_text())
    clips = m["clips"] if isinstance(m, dict) else m
    jit_real = {n: [] for n in names}
    for c in clips:
        tf = ER.REAL / "tracks" / f"{c['id']}.npz"
        if not tf.exists():
            continue
        raw = TR.dedupe(O.tracks(tf))
        raw = {n: d for n, d in raw.items() if (d["area"] > 0).sum() >= 10}
        raw = dict(sorted(raw.items(), key=lambda kv: -(kv[1]["area"] > 0).sum())[:6])
        if not raw:
            continue
        vid = E.read(ER.REAL / c["clip"])
        H, W = vid.shape[1:3]
        fps = float(c["fps"])
        first = min(int(np.argmax(d["area"] > 0)) for d in raw.values())
        for k, iv in enumerate(c["interventions"]):
            t_nat = max(iv["t_e"], first + 3)
            if t_nat > iv.get("t_contact_est", 10 ** 6) - 3:
                continue
            te24 = int(round(t_nat * 24 / fps))
            s0 = max(0, te24 - 8)
            idx = np.clip(np.round((s0 + np.arange(ER.T24)) * fps / 24).astype(int), 0, len(vid) - 1)
            t_e = te24 - s0
            inputs = {}
            for n, d in raw.items():
                uv = d["uv"].astype(np.float32).copy()
                uv[d["area"] <= 0] = np.nan
                inputs[n] = {"uv": uv[idx], "r": TR._radius(d["area"])}
            dl, static = ER.discs_for(iv)
            dl = dl[:: max(1, len(dl) // 8)][:8]
            cx, cy = np.mean([d[0] for d in dl]), np.mean([d[1] for d in dl])
            inputs[INS] = {"uv": np.full((ER.T24, 2), np.nan, np.float32), "c": np.array([cx, cy], np.float32),
                           "r": float(max(d[2] for d in dl)), "static": static, "discs": dl}
            preds = {n: M.predict(net, inputs, t_e, ER.T24, W, H) for n, net in nets.items()}
            preds["physics2d"] = P.predict(inputs, t_e, ER.T24)
            for n in raw:
                for nm, p in preds.items():
                    x = rough(p[n], inputs[n]["uv"], t_e)
                    if x:
                        jit_real[nm].append(x)
    summarise_jitter("real", jit_real)


if __name__ == "__main__":
    main()
