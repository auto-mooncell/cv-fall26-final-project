"""Round 17: evaluate a refiner on Kubric val with the true counterfactual positions.

gen:   for each val pair, the (undegraded) rough composite and its refine mask (src/rough_composite.py) are refined by
       VACE-1.3B + LoRA (or the base model, NAME=none); outside the mask the composite is copied exactly. Saved as
       OUT/<name>/<pair>.npz (video).
score: PSNR and SSIM inside the refine mask (frames >= t_e) of the raw composite and of each refined video against the
       true render, per pair and mean.
strip: labelled strips (source / composite / truth / refined...) for visual inspection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/path/to/project")
sys.path.insert(0, str(ROOT / "src"))
from rough_composite import rough_composite  # noqa: E402

VAL = ROOT / "data/pairs_kub2/val"
RING = False  # --ring: interior of pasted sprites kept (round 17 r2)
GREY = False  # --grey-holes: vacated positions greyed in the input (round 17 r3)
W, H = 480, 272


def pairs(n):
    return sorted(VAL.glob("pair_*.npz"))[:n]


def cmd_gen(a):
    import torch
    from diffusers import WanVACEPipeline
    from PIL import Image
    from eval_synth_consequence import PROMPT
    from zone import composite
    pipe = WanVACEPipeline.from_pretrained(ROOT / "weights/Wan2.1-VACE-1.3B-diffusers", torch_dtype=torch.bfloat16).to("cuda")
    for spec in a.lora:
        name, path = spec.split("=", 1)
        path, _, scale = path.partition("@")
        if path != "none":
            pipe.load_lora_weights(path, weight_name="pytorch_lora_weights.safetensors", adapter_name="x")
            pipe.set_adapters(["x"], adapter_weights=[float(scale or 1.0)])
        d_out = a.out / name
        d_out.mkdir(parents=True, exist_ok=True)
        for f in pairs(a.n):
            if (d_out / f.name).exists():
                continue
            z = np.load(f)
            t_e = int(z["t_e"])
            comp, m = rough_composite(z["source"], z["cond"], z["src_seg"], z["tgt_seg"], t_e, ring=RING, grey_holes=GREY)
            gen = pipe(video=[Image.fromarray(x) for x in comp], mask=[Image.fromarray(r.astype(np.uint8) * 255) for r in m],
                       prompt=PROMPT, negative_prompt="", height=H, width=W, num_frames=len(comp), num_inference_steps=30,
                       guidance_scale=5.0, generator=torch.Generator("cuda").manual_seed(0), output_type="np").frames[0]
            gen = composite((np.clip(gen, 0, 1) * 255).round().astype(np.uint8), comp, m)
            np.savez_compressed(d_out / f.name, video=gen)
            print(name, f.stem, flush=True)
        if path != "none":
            pipe.unload_lora_weights()


def _psnr(a, b):
    mse = float(((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean())
    return 10 * np.log10(255 ** 2 / max(mse, 1e-6))


def _ssim_masked(a, b, m):
    a, b = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mu_a, mu_b = cv2.GaussianBlur(a, (7, 7), 1.5), cv2.GaussianBlur(b, (7, 7), 1.5)
    va = cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu_a ** 2
    vb = cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu_b ** 2
    cov = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu_a * mu_b
    c1, c2 = 6.5025, 58.5225
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(s[m].mean()) if m.any() else float("nan")


def cmd_score(a):
    rows = []
    for f in pairs(a.n):
        z = np.load(f)
        t_e = int(z["t_e"])
        comp, m = rough_composite(z["source"], z["cond"], z["src_seg"], z["tgt_seg"], t_e, ring=RING, grey_holes=GREY)
        tgt = z["target"]
        vids = {"composite": comp, **{n: np.load(a.out / n / f.name)["video"] for n in a.names if (a.out / n / f.name).exists()}}
        sel = [t for t in range(t_e, len(tgt)) if m[t].any()]
        for n, v in vids.items():
            ps = _psnr(v[sel][m[sel]], tgt[sel][m[sel]])
            ss = float(np.nanmean([_ssim_masked(v[t], tgt[t], m[t]) for t in sel]))
            pf = _psnr(v[t_e:], tgt[t_e:])  # whole frames after t_e
            rows.append({"name": n, "pair": f.stem, "psnr": ps, "ssim": ss, "psnr_frame": pf})
    for n in ["composite"] + a.names:
        r = [x for x in rows if x["name"] == n]
        if r:
            print(f"{n:16s} pairs {len(r):2d}  PSNR in mask {np.mean([x['psnr'] for x in r]):6.2f}  SSIM in mask {np.mean([x['ssim'] for x in r]):.3f}"
                  f"  PSNR whole frames {np.mean([x['psnr_frame'] for x in r]):6.2f}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "scores.json").write_text(json.dumps(rows, indent=0))


def cmd_strip(a):
    from PIL import Image
    for f in pairs(a.n)[: a.k]:
        z = np.load(f)
        t_e = int(z["t_e"])
        comp, _ = rough_composite(z["source"], z["cond"], z["src_seg"], z["tgt_seg"], t_e, ring=RING, grey_holes=GREY)
        vids = [("source", z["source"]), ("composite", comp), ("truth", z["target"])]
        vids += [(n, np.load(a.out / n / f.name)["video"]) for n in a.names if (a.out / n / f.name).exists()]
        rows = []
        for n, v in vids:
            idx = [min(int(t_e + q * (len(v) - 1 - t_e)), len(v) - 1) for q in (0.15, 0.4, 0.7, 1.0)]
            tiles = []
            for i in idx:
                tl = cv2.resize(np.ascontiguousarray(v[i]), (240, 136))
                cv2.putText(tl, f"{n} {i}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA)
                tiles.append(tl)
            rows.append(np.concatenate(tiles, 1))
        Image.fromarray(np.concatenate(rows, 0)).save(a.out / f"strip_{f.stem}.jpg", quality=85)
    print("strips", a.k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gen", "score", "strip"))
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--names", nargs="+", default=[])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/refine_eval")
    ap.add_argument("--ring", action="store_true")
    ap.add_argument("--grey-holes", action="store_true")
    a = ap.parse_args()
    global RING, GREY
    RING, GREY = a.ring, a.grey_holes
    {"gen": cmd_gen, "score": cmd_score, "strip": cmd_strip}[a.cmd](a)


if __name__ == "__main__":
    main()
