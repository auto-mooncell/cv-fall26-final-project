"""Evaluate track predictors on TRK-Render (tracker-in-the-loop labelled set).

Inputs per case: source tracker tracks (render 640x360 -> x2 to the 1280x720 frame), radii from mask areas,
intervention discs from gt.npz. Labels: (a) tracker tracks on the target render (as PCVE), (b) exact projected
GT. Reports track-PES (null = paste_only) per predictor with a bootstrap 95% CI over cases, overall and per
intervention kind. Usage:
  eval_trk.py --split dev --model d2b=runs/track_model/d2b_data/model.pt --model d3=... [--out runs/trk_eval/x.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import oracle_sprites as O  # noqa: E402
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402

ROOT = Path("/path/to/project")


def load_case(d: Path):
    g = np.load(d / "gt.npz")
    meta = json.loads((d / "meta.json").read_text())
    st, tt = O.tracks(d / "source_tracks.npz"), O.tracks(d / "target_tracks.npz")
    t_e, T = int(g["t_e"]), g["src_uv"].shape[1]
    inputs, lab_trk, lab_gt = {}, {}, {}
    for n, tr in st.items():
        if (tr["area"] > 0).sum() < 5:
            continue
        uv = tr["uv"].astype(np.float32) * 2
        uv[tr["area"] <= 0] = np.nan
        inputs[n] = {"uv": uv[:T], "r": TR._radius(tr["area"] * 4)}
        i = int(n[3:])
        lab_gt[n] = g["tgt_uv"][i]
        if n in tt:
            u2 = tt[n]["uv"].astype(np.float32) * 2
            u2[tt[n]["area"] <= 0] = np.nan
            lab_trk[n] = u2[:T]
    discs = [tuple(map(float, x)) for x in g["discs"]]
    op = int(g["op"]) if "op" in g.files else 0
    if op:  # round 3: delete / force an existing object
        tgt = f"obj{int(g['op_obj'])}"
        inputs[TR.INS] = {"op": {1: "delete", 2: "force"}[op], "target": tgt, "force": tuple(map(float, g["force_px"])),
                          "discs": []}
        if op == 1:  # a deleted object has no label after t_e (the tracker may latch onto something else)
            for lab in (lab_trk, lab_gt):
                if tgt in lab:
                    lab[tgt] = lab[tgt].copy()
                    lab[tgt][t_e:] = np.nan
    else:
        c = np.mean(np.array(discs)[:, :2], 0).astype(np.float32)
        inputs[TR.INS] = {"uv": np.full((T, 2), np.nan, np.float32), "c": c, "r": max(x[2] for x in discs),
                          "static": bool(g["static"]), "discs": discs}
        lab_gt[TR.INS] = g["ins_uv"]
    if "ins" in tt and not op:
        u2 = tt["ins"]["uv"].astype(np.float32) * 2
        u2[tt["ins"]["area"] <= 0] = np.nan
        lab_trk[TR.INS] = u2[:T]
    base = {"inputs": inputs, "t_e": t_e, "T": T, "W": 1280, "H": 720}
    return {**base, "gt": lab_trk}, {**base, "gt": lab_gt}, meta


def ejected(d: Path) -> bool:
    """Insertion overlapped a scene object: some object's exact GT departs from its source by > 0.5 r within 2 frames."""
    g = np.load(d / "gt.npz")
    if "op" in g.files and int(g["op"]):
        return False
    t = min(int(g["t_e"]) + 2, g["src_uv"].shape[1] - 1)
    dist = np.linalg.norm(g["tgt_uv"][:, t] - g["src_uv"][:, t], axis=-1)
    return bool((dist > 0.5 * np.maximum(g["r_px"], 2)).any())


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--model", action="append", default=[], help="NAME=CKPT")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--contact", action="store_true", help="also score each model + contact layer (option E)")
    ap.add_argument("--exclude-ejected", action="store_true",
                    help="round 4: skip ADD cases whose insertion overlapped an object (GT moves > 0.5 r within 2 frames of t_e)")
    a = ap.parse_args()
    import track_model as M
    models = {s.split("=", 1)[0]: M.load(Path(s.split("=", 1)[1])) for s in a.model}
    rows = []
    for d in sorted((ROOT / "data/trk_render" / a.split).glob("case_*")):
        if not (d / "target_tracks.npz").exists():
            continue
        c_trk, c_gt, meta = load_case(d)
        if len(c_trk["inputs"]) < 2:
            continue
        if a.exclude_ejected and ejected(d):
            continue
        T, t_e = c_trk["T"], c_trk["t_e"]
        preds = {"null": TR.null_prediction(c_trk), "physics2d": P.predict(c_trk["inputs"], t_e, T)}
        for name, net in models.items():
            preds[name] = M.predict(net, c_trk["inputs"], t_e, T, 1280, 720)
            if a.contact:
                import contact_layer as CL
                preds[name + "+E"] = CL.apply(preds[name], c_trk["inputs"], t_e)
        for name, p in preds.items():
            rows.append({"case": d.name, "kind": meta["kind"], "axis": meta.get("ood_axis") or "-", "pred": name,
                         "pes_trk": TR.track_pes(p, c_trk), "pes_gt": TR.track_pes(p, c_gt),
                         "err_trk_px": TR.track_error(p, c_trk) * 1280, "err_gt_px": TR.track_error(p, c_gt) * 1280})
    out = a.out or ROOT / "runs/trk_eval" / f"{a.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    names = list(dict.fromkeys(r["pred"] for r in rows))
    kinds = sorted({r["kind"] for r in rows})
    print(f"split {a.split}: {len({r['case'] for r in rows})} cases")
    for name in names:
        sel = [r for r in rows if r["pred"] == name and not np.isnan(r["pes_trk"])]
        lo, hi = boot_ci([r["pes_trk"] for r in sel])
        per_kind = " ".join(f"{k}={np.nanmean([r['pes_trk'] for r in sel if r['kind'] == k]):+.2f}" for k in kinds)
        axes = sorted({r["axis"] for r in sel})
        if axes != ["-"]:
            per_kind += " || " + " ".join(f"{ax}={np.nanmean([r['pes_trk'] for r in sel if r['axis'] == ax]):+.2f}" for ax in axes)
        print(f"{name:12s} PES_trk {np.mean([r['pes_trk'] for r in sel]):+.3f} [{lo:+.3f},{hi:+.3f}]  "
              f"PES_gt {np.nanmean([r['pes_gt'] for r in sel]):+.3f}  err_trk {np.nanmean([r['err_trk_px'] for r in sel]):.1f}px  | {per_kind}")


if __name__ == "__main__":
    main()
