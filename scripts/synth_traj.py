"""Round 13: does an editor's synthetic "win" correspond to correct object motion?

gen:   generate edits of the first N pairs of each split with VACE-1.3B (+ LoRA, zone mask, seed 0), saved as
       OUT/<name>/<split>/<pair>.npz (uint8 video).
score: for each pair, project the original objects' world trajectories (source and counterfactual) into pixels with
       the generator's camera, track each object in a video from t_e by normalized cross-correlation of its
       appearance at t_e (from the editor's input) in a 40 px window, and score affected objects:
         s       = mean over frames after the paths separate of (e_src - e_tgt) / (e_src + e_tgt)  (+1 = counterfactual)
         correct = at the frame of largest separation, tracked position closer to the counterfactual than half the
                   separation.
       Videos: a generated set (OUT/<name>) or the built-in "gt" (the counterfactual itself) / "copy" (the input).

Usage: synth_traj.py gen --name v5 --lora PATH --splits DIR... --n 100 --out runs/synth_traj
       synth_traj.py score --names gt copy v2 v5 --splits DIR... --n 100 --out runs/synth_traj
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

W, H, WIN = 480, 272, 40
ROOT = Path("/path/to/project")


def matrices(spec):
    import pybullet as p
    c = spec["camera"]
    view = np.array(p.computeViewMatrixFromYawPitchRoll([0.0, 0.0, 0.0], c["dist"], c["yaw"], c["pitch"], 0, 2)).reshape(4, 4).T
    proj = np.array(p.computeProjectionMatrixFOV(c.get("fov", 50.0), W / H, 0.05, 20)).reshape(4, 4).T
    return view, proj, c.get("fov", 50.0)


def project(view, proj, pts):
    """World points (..., 3) -> pixel (..., 2) and depth (...)."""
    hom = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], -1)
    cam = hom @ view.T
    clip = cam @ proj.T
    ndc = clip[..., :3] / clip[..., 3:4]
    uv = np.stack([(ndc[..., 0] + 1) / 2 * W, (1 - ndc[..., 1]) / 2 * H], -1)
    return uv, -cam[..., 2]


def track(video, p0, half, t_e, ref):
    """Track the patch of `ref` around p0 (half-size `half`) through video[t_e+1:]; positions (T, 2), NaN before t_e."""
    T = len(video)
    out = np.full((T, 2), np.nan)
    x, y = int(round(p0[0])), int(round(p0[1]))
    if x - half < 0 or y - half < 0 or x + half >= W or y + half >= H:
        return out
    tpl = ref[y - half:y + half + 1, x - half:x + half + 1].astype(np.float32)
    out[t_e] = p0
    cx, cy = x, y
    for t in range(t_e + 1, T):
        x0, y0 = max(cx - WIN - half, 0), max(cy - WIN - half, 0)
        x1, y1 = min(cx + WIN + half + 1, W), min(cy + WIN + half + 1, H)
        win = video[t][y0:y1, x0:x1].astype(np.float32)
        if win.shape[0] <= tpl.shape[0] or win.shape[1] <= tpl.shape[1]:
            break
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, _, _, loc = cv2.minMaxLoc(res)
        cx, cy = x0 + loc[0] + half, y0 + loc[1] + half
        out[t] = (cx, cy)
    return out


def score_pair(z, video):
    meta = json.loads(bytes(z["meta"]).decode())
    spec, t_e = meta["spec"], int(z["t_e"])
    view, proj, fov = matrices(spec)
    src, d_src = project(view, proj, z["src_traj"].astype(np.float64))
    tgt, _ = project(view, proj, z["tgt_traj"].astype(np.float64))
    f_px = (H / 2) / math.tan(math.radians(fov) / 2)
    rows = []
    for k, o in enumerate(spec["objects"]):
        r_w = o["r"] if o["kind"] == "ball" else 1.2 * max(o["half"])
        r_px = r_w * f_px / max(d_src[t_e, k], 1e-3)
        sep = np.linalg.norm(tgt[:, k] - src[:, k], axis=-1)
        if sep[t_e:].max() <= max(10.0, 1.5 * r_px):
            continue  # not affected by the insertion
        inside = lambda q: (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        D = np.zeros(len(sep), bool)
        D[t_e:] = True
        D &= (sep > max(4.0, 1.2 * r_px)) & inside(src[:, k]) & inside(tgt[:, k])
        if METHOD == "presence":
            # object colour (mean inside a disk at its t_e position in the editor's input) present at the
            # counterfactual position rather than the source position? e = colour distance at each position
            rr = max(2.0, 0.6 * r_px)
            col = disk_mean(z["cond"][t_e], src[t_e, k], rr)
            if col is None:
                continue
            e_s = np.array([colour_dist(video[t], src[t, k], rr, col) for t in range(len(sep))])
            e_t = np.array([colour_dist(video[t], tgt[t, k], rr, col) for t in range(len(sep))])
            D &= ~np.isnan(e_s) & ~np.isnan(e_t)
        else:  # template tracking (failed the round 13 validation gate: noisy on small objects / busy floors)
            half = int(max(3, round(0.8 * r_px)))
            trk = track(video, src[t_e, k], half, t_e, z["cond"][t_e])
            D &= ~np.isnan(trk[:, 0])
            e_s = np.linalg.norm(trk - src[:, k], axis=-1)
            e_t = np.linalg.norm(trk - tgt[:, k], axis=-1)
        if D.sum() < 3:
            continue
        s = float(np.mean(((e_s - e_t) / (e_s + e_t + 1e-6))[D]))
        ts = int(np.flatnonzero(D)[np.argmax(sep[D])])
        correct = bool(e_t[ts] < e_s[ts]) if METHOD == "presence" else bool(e_t[ts] < 0.5 * sep[ts])
        rows.append({"obj": k, "r_px": round(float(r_px), 1), "max_sep_px": round(float(sep[ts]), 1), "s": s,
                     "correct": correct, "frames": int(D.sum())})
    return rows


METHOD = "presence"


def disk_mean(img, c, r):
    x, y = c
    if not (r <= x < W - r and r <= y < H - r):
        return None
    yy, xx = np.ogrid[:H, :W]
    m = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    return img[m].astype(np.float32).mean(0) if m.sum() >= 3 else None


def colour_dist(img, c, r, col):
    m = disk_mean(img, c, r)
    return np.nan if m is None else float(np.abs(m - col).sum())


def cmd_gen(a):
    import torch
    from diffusers import WanVACEPipeline
    from PIL import Image
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from eval_synth_consequence import PROMPT
    from zone import composite, zone_mask
    pipe = WanVACEPipeline.from_pretrained(ROOT / "weights/Wan2.1-VACE-1.3B-diffusers", torch_dtype=torch.bfloat16).to("cuda")
    if a.lora:
        path, _, scale = a.lora.partition("@")  # PATH[@SCALE]
        pipe.load_lora_weights(path, weight_name="pytorch_lora_weights.safetensors", adapter_name="x")
        pipe.set_adapters(["x"], adapter_weights=[float(scale or 1.0)])
    for split in a.splits:
        d_out = a.out / a.name / split.name
        d_out.mkdir(parents=True, exist_ok=True)
        for f in sorted(split.glob("pair_*.npz"))[: a.n]:
            if (d_out / f.name).exists():
                continue
            z = np.load(f)
            cond, t_e = z["cond"], int(z["t_e"])
            fm = zone_mask(z["source"], cond, t_e)
            refs = None
            if a.refs:  # round 16 A: reference images of the movers and the inserted object
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                from refs import reference_images
                refs = reference_images(z["source"], cond, t_e) or None
            gen = pipe(video=[Image.fromarray(x) for x in cond], mask=[Image.fromarray(m.astype(np.uint8) * 255) for m in fm],
                       reference_images=refs, prompt=PROMPT, negative_prompt="", height=H, width=W, num_frames=len(cond), num_inference_steps=30,
                       guidance_scale=5.0, generator=torch.Generator("cuda").manual_seed(0), output_type="np").frames[0]
            gen = composite((np.clip(gen, 0, 1) * 255).round().astype(np.uint8), cond, fm)
            np.savez_compressed(d_out / f.name, video=gen)
            print(a.name, split.name, f.stem, flush=True)


def cmd_score(a):
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in a.names:
        rows = []
        for split in a.splits:
            for f in sorted(split.glob("pair_*.npz"))[: a.n]:
                z = np.load(f, allow_pickle=True)
                if name == "gt":
                    video = z["target"]
                elif name == "copy":
                    video = z["cond"]
                else:
                    g = a.out / name / split.name / f.name
                    if not g.exists():
                        continue
                    video = np.load(g)["video"]
                for r in score_pair(z, video):
                    rows.append({"model": name, "split": split.name, "pair": f.stem, **r})
        (a.out / f"score_{name}.json").write_text(json.dumps(rows, indent=0))
        for split in a.splits:
            sel = [r for r in rows if r["split"] == split.name]
            if not sel:
                continue
            s = np.array([r["s"] for r in sel])
            c = np.array([r["correct"] for r in sel])
            summary[f"{name}/{split.name}"] = {"objects": len(sel), "pairs": len({r["pair"] for r in sel}),
                                               "mean_s": round(float(s.mean()), 3), "se_s": round(float(s.std() / np.sqrt(len(s))), 3),
                                               "correct": round(float(c.mean()), 3)}
            print(f"{name:6s} {split.name:12s} objects {len(sel):4d}  mean s {s.mean():+.3f} (se {s.std() / np.sqrt(len(s)):.3f})"
                  f"  correct {c.mean():.2f}", flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gen", "score"))
    ap.add_argument("--name")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--splits", type=Path, nargs="+", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/synth_traj")
    ap.add_argument("--method", choices=("presence", "track"), default="presence")
    ap.add_argument("--refs", action="store_true", help="gen: pass reference images of movers / insertion (round 16 A)")
    a = ap.parse_args()
    global METHOD
    METHOD = a.method
    {"gen": cmd_gen, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
