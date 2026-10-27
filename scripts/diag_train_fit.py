"""Diagnostic (scratch): does a LoRA reproduce the target on TRAINING pairs? Rows target / gen at 5 frames.
Usage: train_fit.py LORA OUTDIR SEED N [names...]"""
import sys, random
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
R = Path("/path/to/project"); sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import eval_pcve_paste as E
from zone import zone_mask
from diffusers import WanVACEPipeline
lora, out, seed, n = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
files = sorted((R / "data/pairs_real/train").glob("pair_*.npz"))
pick = [R / f"data/pairs_real/train/{x}.npz" for x in sys.argv[5:]] or random.Random(seed).sample(files, n)
pipe = WanVACEPipeline.from_pretrained(R / "weights/Wan2.1-VACE-1.3B-diffusers", torch_dtype=torch.bfloat16).to("cuda")
if lora != "none":
    pipe.load_lora_weights(lora, weight_name="pytorch_lora_weights.safetensors", adapter_name="x"); pipe.set_adapters(["x"], [1.0])
out.mkdir(parents=True, exist_ok=True)
for f in pick:
    d = np.load(f); te = int(d["t_e"]); src, cond, tgt = d["source"], d["cond"], d["target"]
    z = zone_mask(src, cond, te)
    for gs in (5.0, 1.0):
        g = pipe(video=[Image.fromarray(x) for x in cond], mask=[Image.fromarray(r.astype(np.uint8) * 255) for r in z], prompt=E.PROMPT,
                 negative_prompt="", height=E.H, width=E.W, num_frames=E.T, num_inference_steps=30, guidance_scale=gs,
                 generator=torch.Generator("cuda").manual_seed(42), output_type="np").frames[0]
        g = (np.clip(g, 0, 1) * 255).round().astype(np.uint8)
        g = np.where(z[..., None], g, cond)
        np.save(out / f"{f.stem}_gs{gs:g}.npy", g)
        ts = [te, 12, 20, 32, 48]
        rows = []
        for name, v in (("cond", cond), ("target", tgt), (f"gen gs{gs:g}", g)):
            r = []
            for t in ts:
                p = Image.fromarray(v[t]).resize((240, 136)); ImageDraw.Draw(p).text((3, 2), f"{name} {t}", fill=(255, 255, 0)); r.append(np.array(p))
            rows.append(np.concatenate(r, 1))
        Image.fromarray(np.concatenate(rows, 0)).save(out / f"{f.stem}_gs{gs:g}.jpg", quality=85)
        zz = z[te:]
        err = lambda a: float(np.abs(a[te:].astype(np.int16) - tgt[te:].astype(np.int16))[zz].mean())
        print(f.stem, f"gs{gs:g}", "zone L1 gen", round(err(g), 2), "cond", round(err(cond), 2), flush=True)
