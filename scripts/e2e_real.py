"""End-to-end editors on real clips (round 12 review): VACE-1.3B + LoRA with the zone mask, as in eval_pcve_paste.py.

Inputs per pair (scripts/build_review.py --r6b --save-inputs DIR): src.mp4 (the clip window), none.mp4 (the same
window with the intervention composited, nothing reacting = the editor's input), 960x540, 24 fps, meta.json (t_e).
Generation at 480x272, 12 fps, 49 frames; the output is upsampled, repeated to 24 fps and, outside the zone, the
full-resolution input is copied exactly.

Usage: e2e_real.py --inputs DIR --out DIR --lora NAME=PATH[@SCALE] [...] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pcve_paste as E  # noqa: E402
from zone import composite, zone_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0, help="CFG scale (round 20: 1.0 = no CFG keeps movers sharper)")
    ap.add_argument("--half-speed", action="store_true",
                    help="round 14 H: 49 consecutive 24 fps frames instead of every 2nd (motion per frame halved)")
    ap.add_argument("--hide-future", action="store_true",
                    help="round 14 F: grey the source future inside the zone from 2 frames after t_e (as --future-dropout)")
    ap.add_argument("--hide-keep-insert", action="store_true",
                    help="round 20 (with --hide-future): keep the inserted object's pixels (where the input differs from the source)")
    ap.add_argument("--refs", action="store_true",
                    help="round 16 A: reference images of the movers and the inserted object (scripts/refs.py)")
    ap.add_argument("--ring", action="store_true",
                    help="round 17 r2 (with --repair): keep the interior of moved sprites out of the mask (holes + a ring only)")
    ap.add_argument("--grey-holes", action="store_true", help="round 17 r3 (with --ring): grey the vacated positions in the input")
    ap.add_argument("--repair", action="store_true",
                    help="round 16 B: input = the physics composite, mask = where it differs from the none render "
                         "(moved sprites, holes, seams; dilated): the editor only repairs the composite")
    a = ap.parse_args()
    from diffusers import WanVACEPipeline
    pipe = WanVACEPipeline.from_pretrained(E.ROOT / "weights/Wan2.1-VACE-1.3B-diffusers", torch_dtype=torch.bfloat16).to("cuda")
    pairs = sorted(d for d in a.inputs.iterdir() if (d / "meta.json").exists())
    for spec in a.lora:
        name, path = spec.split("=", 1)
        path, _, scale = path.partition("@")
        if path != "none":  # NAME=none: the base model without a LoRA
            pipe.load_lora_weights(path, weight_name="pytorch_lora_weights.safetensors", adapter_name="x")
            pipe.set_adapters(["x"], adapter_weights=[float(scale or 1.0)])
        for d in pairs:
            t_e = json.loads((d / "meta.json").read_text())["t_e"]
            src, base = E.read(d / "src.mp4"), E.read(d / "none.mp4")
            none_full = base
            if a.repair:
                base = E.read(d / "physics.mp4")
            if a.half_speed:  # frames 0..48 of the 24 fps window; the output stays on that 24 fps timeline (49 frames)
                base = base[: E.T]
                src = src[: E.T]
                small = np.stack([cv2.resize(f, (E.W, E.H), interpolation=cv2.INTER_AREA) for f in base])
                src_small = np.stack([cv2.resize(f, (E.W, E.H), interpolation=cv2.INTER_AREA) for f in src])
                t_small = t_e
            else:
                small, t_small = E.down(base, t_e)
                src_small, _ = E.down(src, t_e)
            region = zone_mask(src_small, small, t_small)
            if a.repair:  # only where the composite changed the clip (moved sprites, holes, seams), dilated
                none_small, _ = E.down(none_full, t_e)
                ch = (np.abs(small.astype(np.int16) - none_small.astype(np.int16)).max(-1) > 30).astype(np.uint8)
                region = np.stack([cv2.dilate(f, np.ones((9, 9), np.uint8)) for f in ch]).astype(bool)
                if a.ring:  # holes = changed pixels where the source shows an object; pasted = the rest; keep its interior
                    region = np.stack([cv2.dilate(f, np.ones((11, 11), np.uint8)) for f in ch]).astype(bool)
                    med = np.median(src_small.astype(np.int16), axis=0)
                    obj = np.abs(src_small.astype(np.int16) - med).max(-1) > 25
                    obj = np.stack([cv2.dilate(o.astype(np.uint8), np.ones((5, 5), np.uint8)) for o in obj]).astype(bool)
                    pasted = ch.astype(bool) & ~obj
                    interior = np.stack([cv2.erode(q.astype(np.uint8), np.ones((5, 5), np.uint8)) for q in pasted]).astype(bool)
                    region &= ~interior
                    if a.grey_holes:
                        holes = ch.astype(bool) & obj & region
                        holes[:t_small] = False
                        small = small.copy()
                        small[holes] = 127
                region[:t_small] = False
            refs = None
            if a.refs:
                from refs import reference_images
                refs = reference_images(src_small, small, t_small) or None
            cin = small
            if a.hide_future:
                hide = region.copy()
                hide[: min(t_small + 2, len(hide))] = False
                if a.hide_keep_insert:  # round 14 F greyed the inserted object too
                    hide &= np.abs(small.astype(np.int16) - src_small.astype(np.int16)).max(-1) <= 20
                cin = small.copy()
                cin[hide] = 127
            gen = pipe(video=[Image.fromarray(f) for f in cin], mask=[Image.fromarray(r.astype(np.uint8) * 255) for r in region],
                       reference_images=refs, prompt=E.PROMPT, negative_prompt="", height=E.H, width=E.W, num_frames=E.T, num_inference_steps=a.steps,
                       guidance_scale=a.guidance, generator=torch.Generator("cuda").manual_seed(a.seed), output_type="np").frames[0]
            gen = (np.clip(gen, 0, 1) * 255).round().astype(np.uint8)
            if a.half_speed:
                big = np.stack([cv2.resize(f, (base.shape[2], base.shape[1]), interpolation=cv2.INTER_LINEAR) for f in gen])
                big = composite(big, base, region)
            else:
                big = E.up(gen, base.shape[0], (base.shape[2], base.shape[1]))
                big = composite(big, base, np.repeat(region, 2, axis=0)[: base.shape[0]])
            E.write(a.out / name / f"{d.name}.mp4", big)
            print(name, d.name, "zone px/frame", int(region[t_small:].sum() / max(E.T - t_small, 1)), flush=True)
        if path != "none":
            pipe.unload_lora_weights()


if __name__ == "__main__":
    main()
