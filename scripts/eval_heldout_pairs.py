"""Round 20: track score of an editor on held-out pseudo-pairs (random interventions on the 5 test scenarios, made by
gen_real_pairs.py with CR_SPLIT=test), so arms are compared on ~100+ pairs instead of the 11 v3f clips.
cond = the intervention pasted without consequences (the 'none' arm), target = the physics reference. Generation as in
diag_train_fit.py (zone mask from src/zone.py, ZONE_DILATE respected; outside the zone the cond is copied); score as in
diag_real.py track (position-tolerant: physics +1, none 0). cov06 = zone coverage of the consequence at the default 0.06.
Usage: eval_heldout_pairs.py NAME LORA|base|none|physics OUT_JSON [--shard k --nsh n --seed 42 --dir data/pairs_real/test_heldout --save 8]"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

R = Path("/path/to/project")
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import eval_pcve_paste as E  # noqa: E402
from zone import coverage, zone_mask  # noqa: E402

CAP = 80.0


def foreground(v, bg):
    fg = (np.abs(v - bg).max(-1) > 40).astype(np.uint8)
    return np.stack([cv2.morphologyEx(f, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) for f in fg]).astype(bool)


def chamfer(a, b):
    if not a.any() and not b.any():
        return 0.0
    if not a.any() or not b.any():
        return CAP
    da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)
    return min(0.5 * (float(db[a].mean()) + float(da[b].mean())), CAP)


def track(gen, cond, tgt, te):
    """(rel, D, D_none) or None when physics does not differ from none (a miss)."""
    gen, cond, tgt = (x.astype(np.float32) for x in (gen, cond, tgt))
    bg = np.median(np.concatenate([cond[te:], tgt[te:]]), axis=0)
    fv, fn, fp = foreground(gen, bg), foreground(cond, bg), foreground(tgt, bg)
    frames = [t for t in range(te, len(tgt)) if (np.abs(tgt[t] - cond[t]).max(-1) > 30).sum() >= 20]
    if not frames:
        return None
    D = float(np.mean([chamfer(fv[t], fp[t]) for t in frames]))
    Dn = float(np.mean([chamfer(fn[t], fp[t]) for t in frames]))
    return (Dn - D) / max(Dn + D, 1e-6), D, Dn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("lora")
    ap.add_argument("out", type=Path)
    ap.add_argument("--dir", type=Path, default=R / "data/pairs_real/test_heldout")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nsh", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", type=int, default=8, help="save the generated video of the first N pairs (npz)")
    a = ap.parse_args()
    files = sorted(a.dir.glob("pair_*.npz"))
    mine = files[a.shard::a.nsh]
    pipe = None
    if a.lora.startswith("npz:"):  # generations made elsewhere (h3_edit.py), DIR/{stem}_s{seed}.npz
        src_dir = Path(a.lora[4:])
        mine = [f for f in mine if (src_dir / f"{f.stem}_s{a.seed}.npz").exists()]
    elif a.lora not in ("none", "physics"):
        from diffusers import WanVACEPipeline
        pipe = WanVACEPipeline.from_pretrained(R / "weights" / os.environ.get("VACE_MODEL", "Wan2.1-VACE-1.3B-diffusers"), torch_dtype=torch.bfloat16).to("cuda")
        if a.lora != "base":  # round 22: 'base' = the backbone without a LoRA
            pipe.load_lora_weights(a.lora, weight_name="pytorch_lora_weights.safetensors", adapter_name="x")
            pipe.set_adapters(["x"], [1.0])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in mine:
        d = np.load(f)
        te, src, cond, tgt = int(d["t_e"]), d["source"], d["cond"], d["target"]
        z = zone_mask(src, cond, te)
        if a.lora == "none":
            g = cond
        elif a.lora == "physics":
            g = tgt
        elif a.lora.startswith("npz:"):
            g = np.load(src_dir / f"{f.stem}_s{a.seed}.npz")["gen"]
        else:
            g = pipe(video=[Image.fromarray(x) for x in cond], mask=[Image.fromarray(r.astype(np.uint8) * 255) for r in z],
                     prompt=E.PROMPT, negative_prompt="", height=E.H, width=E.W, num_frames=E.T, num_inference_steps=30,
                     guidance_scale=5.0, generator=torch.Generator("cuda").manual_seed(a.seed), output_type="np").frames[0]
            g = (np.clip(g, 0, 1) * 255).round().astype(np.uint8)
            g = np.where(z[..., None], g, cond)
            if files.index(f) < a.save:
                sd = a.out.parent / "videos" / a.name
                sd.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(sd / f"{f.stem}_s{a.seed}.npz", gen=g)
        tr = track(g, cond, tgt, te)
        c06 = coverage(zone_mask(src, cond, te, dilate_frac=0.06), cond, tgt, te)
        rows.append({"pair": f.stem, "name": a.name, "seed": a.seed, "miss": tr is None, "cov06": c06["coverage"],
                     "rel": None if tr is None else tr[0], "D": None if tr is None else tr[1], "D_none": None if tr is None else tr[2]})
        print(f.stem, a.name, "miss" if tr is None else f"rel {tr[0]:+.3f} D {tr[1]:.1f}", flush=True)
    a.out.write_text(json.dumps(rows, indent=0))


if __name__ == "__main__":
    main()
