"""Round 42: the elicitation layer on a second generator. Wan2.1-VACE-14B (diffusers) video extension, zero-shot, as in
round 29 arm W but at 832x480: the first 9 of 81 frames (16 fps) are the real / edited prefix (window positions
p = 11 - 1.5 (8 - j) of none.mp4, kept by the mask), the rest is generated. Prompt = the arm's prompt.txt + the round-24
TAIL (the same text H3 got). Items: the 10 home items (W1-W7 from runs/r40, W8/W10/W11 from runs/r41), arms S / PF2 / O.
Out runs/r42/wan_<arm>/<W>__wan_s<seed>.npz, gen = 96 frames on the 24 fps clock at 640x360 (frames 0-11 = the input
window), the same layout as the H3 npz, so r41b_strips-style sheets apply.
Usage (venv cosmos25): r42_wan.py --arm S|PF2|O --seed S"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r29_cosmos as C  # noqa: E402  (read, claim, TAIL)
import r29_wan as RW  # noqa: E402  (MODEL, NEG)

OUT = R / "runs/r42"
W, H, NF, KEEP = 832, 480, 81, 9


def inputs(arm):
    """W -> input dir with none.mp4 + prompt.txt for this arm"""
    d = {}
    for w in ("W1", "W2", "W3", "W4", "W5", "W6", "W7"):
        d[w] = R / "runs/r40" / f"inputs_{arm}" / w if arm != "PF2" else R / "runs/r41/inputs_PF2" / w
    for w in ("W8", "W10", "W11"):
        d[w] = R / "runs/r41" / f"inputs_{arm}" / w
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = OUT / f"wan_{a.arm}"
    out.mkdir(parents=True, exist_ok=True)
    inp = inputs(a.arm)
    todo = [w for w in inp if not (out / f"{w}__wan_s{a.seed}.npz").exists()]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    vae = AutoencoderKLWan.from_pretrained(RW.MODEL, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(RW.MODEL, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    grey, black, white = Image.new("RGB", (W, H), (128, 128, 128)), Image.new("L", (W, H), 0), Image.new("L", (W, H), 255)
    pos = [11 - 1.5 * (KEEP - 1 - j) for j in range(KEEP)]
    for w in todo:
        dst = out / f"{w}__wan_s{a.seed}.npz"
        if dst.exists() or not C.claim(dst):
            continue
        t0 = time.time()
        win = C.read(inp[w] / "none.mp4")
        pre = [Image.fromarray(win[max(0, int(round(p)))]).resize((W, H), Image.BICUBIC) for p in pos]
        prompt = (inp[w] / "prompt.txt").read_text().strip() + C.TAIL
        vid = pipe(video=pre + [grey] * (NF - KEEP), mask=[black] * KEEP + [white] * (NF - KEEP), prompt=prompt,
                   negative_prompt=RW.NEG, height=H, width=W, num_frames=NF,
                   generator=torch.Generator("cuda").manual_seed(a.seed), output_type="np").frames[0]
        vid = (np.asarray(vid) * 255).round().clip(0, 255).astype(np.uint8)
        res = [np.asarray(Image.fromarray(win[k] if k <= 11 else vid[min(NF - 1, int(round(KEEP - 1 + (k - 11) / 1.5)))])
                          .resize((640, 360), Image.BILINEAR)) for k in range(96)]
        np.savez_compressed(str(dst)[:-4] + ".tmp.npz", gen=np.stack(res), t_e=8, pinned_frames=12)
        Path(str(dst)[:-4] + ".tmp.npz").rename(dst)
        print(w, a.arm, a.seed, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
