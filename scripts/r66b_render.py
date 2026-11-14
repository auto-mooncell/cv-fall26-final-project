"""Round 66b renders (venv sgr_vdn_h3): arm P40 on runs/r66b/inputs/<id> (cond = inject = P0, the source-appearance
composite on VPE's paths). Round-55d mechanism as round 66: rows up to the end of the edit frame's latent group pinned
to cond, later tokens outside the object-sized zone pinned to cond, tokens inside start from P0 noised to sigma 0.40,
50-step base H3, seed 42, decoded at 720 x 1280. Out: runs/r66b/h3_P40/<id>.mp4.
Usage: r66b_render.py [--ids a,b] [--sigma 40]"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/path/to/project/scripts")
import r24_h3 as RH  # noqa: E402
import r25_h3real19 as R25  # noqa: E402
import r66  # noqa: E402
import r66b  # noqa: E402
from r66_render import _F  # noqa: E402

H = RH.H
O = r66b.O


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--sigma", type=int, default=40)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import r24_prompts as RP
    RH.TAIL = RP.TAIL
    RH.F = _F()
    ids = a.ids.split(",") if a.ids else sorted(d.name for d in (O / "inputs").iterdir() if (d / "meta.json").exists())
    R25.OUT = O
    R25.encode({i: (O / "inputs" / i / "prompt.txt").read_text().strip() + RP.TAIL for i in ids}, "prompts")
    arm = f"P{a.sigma}"
    js = [i for i in ids if not (O / f"h3_{arm}" / f"{i}.mp4").exists()]
    print("todo", len(js), flush=True)
    if not js:
        return
    dev = "cuda"
    tr = RH.MiniMaxH3Transformer3DModel.from_pretrained(H.BASE, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev).eval()
    vae = RH.AutoencoderKLMiniMaxH3.from_pretrained(H.UP, subfolder="vae").to(dev).eval()
    for i in js:
        dst = O / f"h3_{arm}" / f"{i}.mp4"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or not RH.claim(dst):
            continue
        m = json.load(open(O / "inputs" / i / "meta.json"))
        cond, _ = r66.read(O / "inputs" / i / "none.mp4")
        inj, _ = r66.read(O / "inputs" / i / "src.mp4")
        zone = r66b.zone_load(i)
        T, t_e = len(cond), m["t_e"]
        pr = torch.load(O / "prompts" / f"{i}.pt", map_location="cpu", weights_only=False)
        emb, tags = pr["prompt_embeds"].to(dev, torch.bfloat16), pr["text_token_tags"]
        groups = H.latent_frames_of(RH.align_num_frames(T, 17, 5))
        hold = max(next(gr for gr in groups if t_e in gr)) + 1
        t0 = time.time()
        out = RH.run(tr, vae, emb, tags, cond, hold, a.steps, a.seed, dev, inject=inj, inject_sigma=a.sigma / 100, zone=zone)
        tmp = dst.with_suffix(".tmp.mp4")
        r66.write(tmp, out[:T], m["fps"], "10")
        tmp.rename(dst)
        print(i, arm, f"T {T} t_e {t_e} pinned {hold}", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
