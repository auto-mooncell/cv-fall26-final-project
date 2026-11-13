"""Round 66 renders (venv sgr_vdn_h3): arms S85 / S95 on runs/r66/inputs/<id>. The round-55d mechanism (r24_h3.run with
zone + inject): cond = none.mp4 (C: source outside the zone, VPE inside), rows up to the end of the edit frame's
latent group pinned to cond, later tokens outside the zone pinned to cond, tokens inside started from src.mp4 (VPE's
output) noised to sigma 0.85 / 0.95 and denoised by the 50-step base H3, seed 42. The prompt is the per-variant
caption (scene and objects after the edit, no motion) + r24_prompts.TAIL.
One change from r24_h3.run's output: decoded at 720 x 1280 instead of 360 x 640 (rendering quality is the question),
by redirecting its final resize. Out: runs/r66/h3_<arm>/<id>.mp4 (crf 10, source fps). Claims as r24_h3.
Usage: r66_render.py --arms S85,S95 [--ids a,b] [--steps 50] [--seed 42]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/path/to/project/scripts")
import r24_h3 as RH  # noqa: E402
import r25_h3real19 as R25  # noqa: E402
import r66  # noqa: E402

H = RH.H
ROOT = Path("/path/to/project")
O = ROOT / "runs/r66"


class _F:
    """torch.nn.functional with the final 360 x 640 resize of r24_h3.run redirected to 720 x 1280"""
    def __getattr__(self, k):
        return getattr(torch.nn.functional, k)

    @staticmethod
    def interpolate(x, size=None, **kw):
        if size is not None and tuple(size) == (360, 640):
            size = (720, 1280)
        return torch.nn.functional.interpolate(x, size=size, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="S85,S95")
    ap.add_argument("--ids", default="")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import r24_prompts as RP
    RH.TAIL = RP.TAIL
    RH.F = _F()
    ids = a.ids.split(",") if a.ids else sorted(d.name for d in (O / "inputs").iterdir() if (d / "meta.json").exists())
    R25.OUT = O
    R25.encode({i: (O / "inputs" / i / "prompt.txt").read_text().strip() + RP.TAIL for i in ids}, "prompts")
    arms = a.arms.split(",")
    js = [(i, s) for s in arms for i in ids if not (O / f"h3_{s}" / f"{i}.mp4").exists()]
    print("todo", len(js), flush=True)
    if not js:
        return
    dev = "cuda"
    tr = RH.MiniMaxH3Transformer3DModel.from_pretrained(H.BASE, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev).eval()
    vae = RH.AutoencoderKLMiniMaxH3.from_pretrained(H.UP, subfolder="vae").to(dev).eval()
    for i, s in js:
        dst = O / f"h3_{s}" / f"{i}.mp4"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or not RH.claim(dst):
            continue
        m = json.load(open(O / "inputs" / i / "meta.json"))
        cond, _ = r66.read(O / "inputs" / i / "none.mp4")
        vpe, _ = r66.read(O / "inputs" / i / "src.mp4")
        zone = r66.zone_load(i)
        T, t_e = len(cond), m["t_e"]
        assert len(vpe) == T and len(zone) == T, (i, T, len(vpe), len(zone))
        pr = torch.load(O / "prompts" / f"{i}.pt", map_location="cpu", weights_only=False)
        emb, tags = pr["prompt_embeds"].to(dev, torch.bfloat16), pr["text_token_tags"]
        groups = H.latent_frames_of(RH.align_num_frames(T, 17, 5))
        hold = max(next(gr for gr in groups if t_e in gr)) + 1
        t0 = time.time()
        out = RH.run(tr, vae, emb, tags, cond, hold, a.steps, a.seed, dev, inject=vpe, inject_sigma=int(s[1:]) / 100,
                     zone=zone)
        assert out.shape[1:3] == (720, 1280), out.shape
        tmp = dst.with_suffix(".tmp.mp4")
        r66.write(tmp, out[:T], m["fps"], "10")
        tmp.rename(dst)
        print(i, s, f"T {T} t_e {t_e} pinned {hold}", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
