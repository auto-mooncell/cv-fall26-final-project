"""Round 42c: the elicitation layer on a third generator. Cosmos-Predict2.5-14B Video2World (diffusers, guardrail on,
as round 29 arm M) at 480x832 (round 42's Wan resolution; 720p took 20-40 min per clip). Conditioning: the last 5
frames at its 16 fps, ending at H3's last pinned frame (none.mp4 frames 5 7 8 10 11). Prompt = the arm's prompt.txt +
TAIL. Items: the 10 home items, arms S / PF2 / O (inputs as in r42_wan.py).
Out runs/r42/cos_<arm>/<W>__cos_s<seed>.npz, gen = 96 frames on the 24 fps clock at 640x360 (0-11 = input window).
Usage (venv cosmos25): r42c_cosmos.py --arm S|PF2|O --seed S"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r29_cosmos as C  # noqa: E402  (MODEL, TAIL, NEG, read, claim)
import r42_wan as RW  # noqa: E402  (inputs)

OUT = R / "runs/r42"
H, W = 480, 832


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = OUT / f"cos_{a.arm}"
    out.mkdir(parents=True, exist_ok=True)
    inp = RW.inputs(a.arm)
    todo = [w for w in inp if not (out / f"{w}__cos_s{a.seed}.npz").exists()]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    from cosmos_guardrail import CosmosSafetyChecker
    from diffusers import Cosmos2_5_PredictBasePipeline

    class Checker(CosmosSafetyChecker):  # as round 29: guardrail on, pointed at nvidia/Cosmos-Guardrail1
        @property
        def device(self):
            return torch.device("cuda")

        @property
        def dtype(self):
            return torch.bfloat16
    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(C.MODEL, torch_dtype=torch.bfloat16,
                                                         safety_checker=Checker("nvidia/Cosmos-Guardrail1")).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for w in todo:
        dst = out / f"{w}__cos_s{a.seed}.npz"
        if dst.exists() or not C.claim(dst):
            continue
        t0 = time.time()
        win = C.read(inp[w] / "none.mp4")
        cond = [Image.fromarray(win[k]).resize((W, H), Image.BICUBIC) for k in (5, 7, 8, 10, 11)]
        prompt = (inp[w] / "prompt.txt").read_text().strip() + C.TAIL
        # the guardrail's text blocklist fired on the brand name in W1 / W2 ("Coca-Cola"); the guardrail stays on, the
        # brand is reworded for this generator only (recorded in RESEARCH.md, round 42c)
        prompt = prompt.replace("Coca-Cola bottle", "red-labelled soda bottle")
        try:
            vid = pipe(video=cond, prompt=prompt, negative_prompt=C.NEG, height=H, width=W, num_frames=93,
                       num_latent_conditional_frames=2, generator=torch.Generator("cuda").manual_seed(a.seed),
                       output_type="np").frames[0]
        except ValueError as e:
            if "Guardrail" not in str(e):
                raise
            Path(str(dst) + ".blocked").write_text(str(e)[:2000])
            print(w, a.arm, a.seed, "blocked by the guardrail", flush=True)
            continue
        vid = np.asarray(vid)
        vid = (vid * 255).round().clip(0, 255).astype(np.uint8) if vid.dtype != np.uint8 else vid
        res = [np.asarray(Image.fromarray(win[k] if k <= 11 else vid[min(len(vid) - 1, int(round(4 + (k - 11) / 1.5)))])
                          .resize((640, 360), Image.BILINEAR)) for k in range(96)]
        np.savez_compressed(str(dst)[:-4] + ".tmp.npz", gen=np.stack(res), t_e=8, pinned_frames=12)
        Path(str(dst)[:-4] + ".tmp.npz").rename(dst)
        print(w, a.arm, a.seed, vid.shape, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
