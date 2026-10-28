"""Round 22: a fast proxy for the held-out track score -- denoising error of an editor on held-out pairs, no sampling.

Question: does a minutes-long, no-sampling measure rank editors like the track score (hours of generation)?
Decision it changes: if it does, future arms (backbones, data sources) are screened on it at small step counts before
any long run or full evaluation.
Per pair, latents are encoded once and cached (VAE frozen; zone mask from src/zone.py as in training). For fixed
sigmas and fixed noise (same for every editor, so differences are paired) it records the flow-matching error
  tgt  : on the target (physics reference / filmed consequence)
  copy : on the paste video (cond, no consequence), same noise and sigma
averaged over the change latents (target differs from cond after t_e) and over the zone latents.
'pref' = copy - tgt > 0: the editor prefers the consequence to copying.
Usage: proxy_loss.py NAME LORA|none OUT_JSON [--dir D ...] [--sigmas ...]"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

R = Path("/path/to/project")
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
from train_vace_lora import PROMPT, _latent, _zone_latents, encode  # noqa: E402
from zone import zone_mask  # noqa: E402

CACHE = R / "runs/proxy/cache"


def change_mask(cond, target, te):
    chg = np.abs(target.astype(np.int16) - cond.astype(np.int16)).max(-1) > 25
    chg[:te] = False
    return np.stack([cv2.dilate(c.astype(np.uint8), np.ones((9, 9), np.uint8)) for c in chg]).astype(bool)


def cached(pipe, f, device, dtype):
    p = CACHE / f.parent.name / f"{f.stem}.pt"
    if p.exists():
        return torch.load(p, map_location=device)
    d = np.load(f)
    te, src, cond, tgt = int(d["t_e"]), d["source"], d["cond"], d["target"]
    z = zone_mask(src, cond, te)
    ctx, x0 = encode(pipe, cond, tgt, te, device, dtype, z)
    xc = _latent(pipe, cond, device, dtype)
    c = {"ctx": ctx, "x0": x0, "xc": xc, "zone": _zone_latents(z, x0.shape, device),
         "chg": _zone_latents(change_mask(cond, tgt, te) & z, x0.shape, device)}
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in c.items()}, p)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("lora")
    ap.add_argument("out", type=Path)
    ap.add_argument("--dir", type=Path, nargs="+", default=[R / "data/pairs_real/test_heldout", R / "data/pairs_real/rev_pt_v2"])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--noises", type=int, default=2)
    a = ap.parse_args()
    from diffusers import WanVACEPipeline
    device, dtype = "cuda", torch.bfloat16
    pipe = WanVACEPipeline.from_pretrained(R / "weights" / os.environ.get("VACE_MODEL", "Wan2.1-VACE-1.3B-diffusers"), torch_dtype=dtype).to(device)
    with torch.no_grad():
        pe, _ = pipe.encode_prompt(PROMPT, negative_prompt="", do_classifier_free_guidance=True, device=device)
    if a.lora not in ("none", "base"):  # base = the backbone without a LoRA
        pipe.load_lora_weights(a.lora, weight_name="pytorch_lora_weights.safetensors", adapter_name="x")
        pipe.set_adapters(["x"], [1.0])
    tr = pipe.transformer.eval()
    scale = torch.ones(len(tr.config.vace_layers), device=device, dtype=dtype)
    rows = []
    for dd in a.dir:
        for k, f in enumerate(sorted(dd.glob("*.npz"))):
            c = cached(pipe, f, device, dtype)
            x0, xc = c["x0"].float(), c["xc"].float()
            rec = {"set": dd.name, "pair": f.stem, "n_chg": int(c["chg"].sum())}
            for s in a.sigmas:
                acc = {"tgt_chg": 0.0, "copy_chg": 0.0, "tgt_zone": 0.0, "copy_zone": 0.0}
                for j in range(a.noises):
                    g = torch.Generator(device).manual_seed(1000 * k + 10 * j + int(s * 100))
                    eps = torch.randn(x0.shape, generator=g, device=device)
                    for tag, x in (("tgt", x0), ("copy", xc)):
                        xt = ((1 - s) * x + s * eps).to(dtype)
                        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                            pred = tr(hidden_states=xt, timestep=torch.tensor([s * 1000], device=device), encoder_hidden_states=pe,
                                      control_hidden_states=c["ctx"].to(dtype), control_hidden_states_scale=scale, return_dict=False)[0]
                        err = ((pred.float() - (eps - x)) ** 2).mean(1)[0]
                        acc[f"{tag}_chg"] += float(err[c["chg"]].mean()) / a.noises
                        acc[f"{tag}_zone"] += float(err[c["zone"]].mean()) / a.noises
                rec.update({f"{kk}@{s}": round(v, 5) for kk, v in acc.items()})
            rows.append(rec)
            print(a.name, f.stem, {kk: v for kk, v in rec.items() if kk.startswith("tgt_chg")}, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=0))


if __name__ == "__main__":
    main()
