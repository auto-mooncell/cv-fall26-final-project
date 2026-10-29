"""Round 22: the i2v level of the context ladder with a real image-to-video model (Wan2.2-TI2V-5B) instead of VACE's
frame-extension mode, which invents objects. The edited frame t (cond[t]) is the input image; the generated frames
replace everything from t on (full frame), spliced after cond[:t]. Generation at 480x832 (TI2V's VAE needs multiples
of 32), downsampled to 480x272 for the metrics of eval_ladder.py.
Usage: eval_ladder_ti2v.py NAME OUT_JSON [--dir D --max N --save 8 --seed 42 --prompt insert|neutral|empty|scene]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

R = Path("/path/to/project")
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import eval_ladder as L  # noqa: E402
import eval_pcve_paste as E  # noqa: E402
from zone import coverage, zone_mask  # noqa: E402

GH, GW = 480, 832


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("out", type=Path)
    ap.add_argument("--dir", type=Path, default=R / "data/pairs_real/test_heldout")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--save", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", choices=["insert", "neutral", "empty", "scene", "generic"], default="generic")
    a = ap.parse_args()
    prompt = {"insert": E.PROMPT, "neutral": L.NEUTRAL, "empty": "", "scene": L.SCENE, "generic": L.GENERIC}[a.prompt]
    from diffusers import WanImageToVideoPipeline
    pipe = WanImageToVideoPipeline.from_pretrained(R / "weights/Wan2.2-TI2V-5B-Diffusers", torch_dtype=torch.bfloat16).to("cuda")
    files = sorted(a.dir.glob("pair_*.npz"))
    if a.max:
        files = files[: a.max]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, f in enumerate(files):
        d = np.load(f)
        te, src, cond, tgt = int(d["t_e"]), d["source"], d["cond"], d["target"]
        z = zone_mask(src, cond, te)
        if a.prompt == "scene":
            prompt = L.scene_prompt(f.stem)
        n = E.T - te
        n4 = n if n % 4 == 1 else n + (4 - (n - 1) % 4)
        img = Image.fromarray(cond[te]).resize((GW, GH), Image.BICUBIC)
        g = pipe(image=img, prompt=prompt, negative_prompt="", height=GH, width=GW, num_frames=n4, num_inference_steps=30,
                 guidance_scale=5.0, generator=torch.Generator("cuda").manual_seed(a.seed), output_type="np").frames[0]
        g = (np.clip(g, 0, 1) * 255).round().astype(np.uint8)
        g = np.stack([np.array(Image.fromarray(x).resize((E.W, E.H), Image.LANCZOS)) for x in g[:n]])
        g = np.concatenate([cond[:te], g])
        if k < a.save:
            sd = a.out.parent / "videos" / a.name
            sd.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sd / f"{f.stem}_s{a.seed}.npz", gen=g)
        m = L.metrics(g, cond, tgt, te, z)
        m.update({"pair": f.stem, "name": a.name, "mode": "i2v_ti2v5b", "seed": a.seed, "t_e": te,
                  "cov06": coverage(zone_mask(src, cond, te, dilate_frac=0.06), cond, tgt, te)["coverage"]})
        rows.append(m)
        print(f.stem, a.name, "miss" if m["miss"] else f"full {m['rel_full']:+.3f} zone {m['rel_zone']:+.3f} pres {m['pres']:.1f} seam {m['seam']:.1f}/{m['seam_ref']:.1f}", flush=True)
        a.out.write_text(json.dumps(rows, indent=0))


if __name__ == "__main__":
    main()
