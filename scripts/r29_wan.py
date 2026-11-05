"""Round 29 arm W (venv cosmos25): Wan2.1-VACE-14B (diffusers) video extension, zero-shot. The first 9 of 81 frames
(16 fps, 1280 x 720) are the real prefix, kept by the mask (black = keep, white = generate; generated frames are grey in
the input video); they end where H3's 12 pinned frames end (24 fps window frame 11):
  A_* (unedited): exact 16 fps frames from the 30 fps source (window position p = 11 - 1.5 (8 - j))
  B_* (cup / box in every frame): nearest frames of the 24 fps none.mp4 (p = -1 clamped to 0)
Prompt = the round-28 prompt.txt + the round-24 TAIL; Wan's standard negative prompt; pipeline defaults otherwise.
Out runs/r29/wan/<pair>__wan_s<seed>.npz: gen = 96 frames on the round-28 24 fps clock (0-11 = input window, then Wan
frame 8 + (k - 11) / 1.5), 360 x 640. Usage: r29_wan.py --seed S [--only A_,B_]"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import r29_cosmos as C  # read, claim, INP, RAW, TAIL

ROOT = Path("/path/to/project")
OUT = ROOT / "runs/r29/wan"
MODEL = "Wan-AI/Wan2.1-VACE-14B-diffusers"
NEG = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, "
       "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly "
       "drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many "
       "people in the background, walking backwards")
W, H, NF, KEEP = 1280, 720, 81, 9


def prefix(pair):
    d = C.INP / pair
    pos = [11 - 1.5 * (KEEP - 1 - j) for j in range(KEEP)]
    if pair.startswith("A_"):
        m = json.load(open(d / "meta.json"))
        fr = C.read(next(C.RAW.rglob(m["clip"])), (W, H))
        return [Image.fromarray(fr[int(round(m["t_src30"] - 10 + 1.25 * p))]) for p in pos]
    v = C.read(d / "none.mp4")
    return [Image.fromarray(v[max(0, int(round(p)))]).resize((W, H), Image.BICUBIC) for p in pos]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default="A_,B_")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = sorted(p.name for p in C.INP.iterdir() if p.name.startswith(tuple(a.only.split(","))))
    todo = [p for p in pairs if not (OUT / f"{p}__wan_s{a.seed}.npz").exists()]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    grey, black, white = Image.new("RGB", (W, H), (128, 128, 128)), Image.new("L", (W, H), 0), Image.new("L", (W, H), 255)
    for p in todo:
        dst = OUT / f"{p}__wan_s{a.seed}.npz"
        if dst.exists() or not C.claim(dst):
            continue
        t0 = time.time()
        pre = prefix(p)
        video = pre + [grey] * (NF - KEEP)
        mask = [black] * KEEP + [white] * (NF - KEEP)
        prompt = (C.INP / p / "prompt.txt").read_text().strip() + C.TAIL
        out = pipe(video=video, mask=mask, prompt=prompt, negative_prompt=NEG, height=H, width=W, num_frames=NF,
                   generator=torch.Generator("cuda").manual_seed(a.seed), output_type="np").frames[0]
        vid = (np.asarray(out) * 255).round().clip(0, 255).astype(np.uint8)
        win = C.read(C.INP / p / ("src.mp4" if p.startswith("A_") else "none.mp4"))
        res = [np.asarray(Image.fromarray(win[k] if k <= 11 else vid[min(NF - 1, int(round(KEEP - 1 + (k - 11) / 1.5)))]).resize((640, 360), Image.BILINEAR))
               for k in range(96)]
        np.savez_compressed(str(dst)[:-4] + ".tmp.npz", gen=np.stack(res), t_e=8, pinned_frames=12)
        Path(str(dst)[:-4] + ".tmp.npz").rename(dst)
        print(p, "wan", vid.shape, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
