"""Consequence score on synthetic insertion pairs: does the model move toward the target or stay with the paste?

For frames >= t_e, the consequence region R is where the target differs from the naive-paste input
(|target - cond| > 30 on any channel, dilated): pixels that change only because objects react to the
insertion. Within R we compare the generated video with both:
  d_tgt  = mean |gen - target|,  d_cond = mean |gen - cond|
  consequence_win = d_tgt < d_cond   (moved toward the correct consequence)
  rel = (d_cond - d_tgt) / (d_cond + d_tgt)  in [-1, 1]
Outside R (static background etc.) the preservation error is mean |gen - target|.
Runs zero-shot VACE-1.3B and, if --lora is given, the LoRA, on the first N pairs of each split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import WanVACEPipeline
from PIL import Image

PROMPT = ("A realistic physics video. A new object is placed in the scene; the other objects keep their "
          "original motion until they reach it, then collide with it or are blocked by it.")


def scores(gen, cond, target, t_e):
    g, c, t = (x[t_e:].astype(np.float32) for x in (gen, cond, target))
    r = (np.abs(t - c).max(-1) > 30).astype(np.uint8)
    r = np.stack([cv2.dilate(f, np.ones((5, 5), np.uint8)) for f in r]).astype(bool)
    if r.sum() < 50:
        return None
    d_tgt = float(np.abs(g - t)[r].mean())
    d_cond = float(np.abs(g - c)[r].mean())
    keep = float(np.abs(g - t)[~r].mean())
    return {"d_tgt": d_tgt, "d_cond": d_cond, "win": d_tgt < d_cond,
            "rel": (d_cond - d_tgt) / max(d_cond + d_tgt, 1e-6), "preserve_err": keep, "region_px": int(r.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--splits", type=Path, nargs="+", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mask-mode", choices=("full", "zone"), default="full")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from zone import composite, zone_mask
    pipe = WanVACEPipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda")
    rows = []
    variants = [("zero_shot", None)] + ([("lora", a.lora)] if a.lora else [])
    for name, lora in variants:
        if lora is not None:
            pipe.load_lora_weights(lora, weight_name="pytorch_lora_weights.safetensors", adapter_name="insert")
        for split in a.splits:
            for f in sorted(split.glob("pair_*.npz"))[: a.n]:
                d = np.load(f)
                cond, target, t_e = d["cond"], d["target"], int(d["t_e"])
                meta = json.loads(bytes(d["meta"]).decode())
                h, w = cond.shape[1:3]
                if a.mask_mode == "zone":
                    fm = zone_mask(d["source"], cond, t_e)
                else:
                    fm = np.zeros(cond.shape[:3], bool); fm[t_e:] = True
                gen = pipe(video=[Image.fromarray(x) for x in cond],
                           mask=[Image.fromarray(fm[i].astype(np.uint8) * 255) for i in range(len(cond))],
                           prompt=PROMPT, negative_prompt="", height=h, width=w, num_frames=len(cond),
                           num_inference_steps=a.steps, guidance_scale=5.0,
                           generator=torch.Generator("cuda").manual_seed(0), output_type="np").frames[0]
                gen = (np.clip(gen, 0, 1) * 255).round().astype(np.uint8)
                if a.mask_mode == "zone":
                    gen = composite(gen, cond, fm)  # outside the zone: copy the input exactly
                s = scores(gen, cond, target, t_e)
                row = {"variant": name, "split": split.name, "pair": f.stem, "kind": meta["kind"], "t_e": t_e, **(s or {"skipped": True})}
                rows.append(row)
                print(row, flush=True)
        if lora is not None:
            pipe.unload_lora_weights()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1))
    for name, _ in variants:
        for split in a.splits:
            sel = [r for r in rows if r["variant"] == name and r["split"] == split.name and "win" in r]
            if sel:
                print(f"{name:10s} {split.name:12s} n={len(sel)} win_rate={np.mean([r['win'] for r in sel]):.2f} "
                      f"rel={np.mean([r['rel'] for r in sel]):+.3f} preserve_err={np.mean([r['preserve_err'] for r in sel]):.1f}")


if __name__ == "__main__":
    main()
