"""Round 20 diagnostic: VAE round trip of the reference physics composites on the held-out real pairs, through the same
480x272 / 12 fps path as scripts/e2e_real.py (zone composite back into the full-res input). If the round trip already
loses the consequence (reaction score far below +1) or object identity, the end-to-end ceiling is set by the VAE."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/path/to/project")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import json
import eval_pcve_paste as E  # noqa: E402
from zone import composite, zone_mask  # noqa: E402
from diffusers import AutoencoderKLWan  # noqa: E402

inp, out = ROOT / sys.argv[1], ROOT / "runs/e2e_real" / sys.argv[2]
out.mkdir(parents=True, exist_ok=True)
vae = AutoencoderKLWan.from_pretrained(ROOT / "weights/Wan2.1-VACE-1.3B-diffusers", subfolder="vae", torch_dtype=torch.float32).cuda()
for d in sorted(x for x in inp.iterdir() if (x / "meta.json").exists()):
    t_e = json.loads((d / "meta.json").read_text())["t_e"]
    src, base, phys = E.read(d / "src.mp4"), E.read(d / "none.mp4"), E.read(d / "physics.mp4")
    small, t_small = E.down(phys, t_e)
    src_small, _ = E.down(src, t_e)
    none_small, _ = E.down(base, t_e)
    region = zone_mask(src_small, none_small, t_small)
    x = torch.from_numpy(small).cuda().float().permute(3, 0, 1, 2)[None] / 127.5 - 1
    with torch.no_grad():
        rec = vae.decode(vae.encode(x).latent_dist.mode()).sample
    rec = ((rec[0].permute(1, 2, 3, 0).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
    big = E.up(rec, base.shape[0], (base.shape[2], base.shape[1]))
    big = composite(big, base, np.repeat(region, 2, axis=0)[: base.shape[0]])
    E.write(out / f"{d.name}.mp4", big)
    print(d.name, flush=True)
