"""Round 29 arm M (venv cosmos25): Cosmos-Predict2.5-14B Video2World (diffusers, base/post-trained, its guardrail on)
continuing the round-28 prefixes. Cosmos conditions on the LAST 5 frames of the input clip at its 16 fps; they end where
H3's 12 pinned frames end (24 fps window frame 11):
  A_* (unedited): exact 16 fps frames from the 30 fps source (window frame k <-> source frame t - 10 + 1.25 k)
  B_* (cup / box pasted in every frame): nearest frames 5, 7, 8, 10, 11 of the 24 fps none.mp4 (+-1/48 s jitter)
Prompt = the round-28 prompt.txt + the round-24 TAIL; negative prompt = the pipeline's example; 36 steps, guidance 7,
704 x 1280, 93 frames. Out runs/r29/cosmos/<pair>__cos_s<seed>.npz: gen = 96 frames on the round-28 24 fps clock
(frames 0-11 = the input window, then Cosmos frame 4 + (k - 11) / 1.5), 360 x 640.
Usage: r29_cosmos.py --seed S [--only A_,B_]"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

ROOT = Path("/path/to/project")
INP = ROOT / "runs/r28/inputs"
OUT = ROOT / "runs/r29/cosmos"
RAW = ROOT / "data/real_eval/raw"
MODEL = "/path/to/.huggingface/hub/models--nvidia--Cosmos-Predict2.5-14B/snapshots/93921019112437e27a752a098f88e477e996c98f"
TAIL = " The camera does not move. Everything moves according to real-world physics; objects that touch each other react naturally. Realistic, sharp, natural lighting."
NEG = ("The video captures a series of frames showing ugly scenes, static with no motion, motion blur, over-saturation, shaky "
       "footage, low resolution, grainy texture, pixelated images, poorly lit areas, underexposed and overexposed scenes, poor "
       "color balance, washed out colors, choppy sequences, jerky movements, low frame rate, artifacting, color banding, "
       "unnatural transitions, outdated special effects, fake elements, unconvincing visuals, poorly edited content, jump cuts, "
       "visual noise, and flickering. Overall, the video is of poor quality.")


def read(p, size=None):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24", **({"width": size[0], "height": size[1]} if size else {})) for f in c.decode(video=0)])


def claim(dst):
    c = str(dst) + ".claim"
    try:
        if time.time() - os.path.getmtime(c) > 3600:
            os.remove(c)
    except OSError:
        pass
    try:
        os.close(os.open(c, os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def cond_frames(pair):
    d = INP / pair
    if pair.startswith("A_"):
        m = json.load(open(d / "meta.json"))
        clip = next(RAW.rglob(m["clip"]))
        fr = read(clip, (1280, 720))
        s = m["t_src30"] - 10 + 13.75 - np.arange(4, -1, -1) * 30 / 16
        return [Image.fromarray(fr[int(round(x))]) for x in s]
    v = read(d / "none.mp4")
    return [Image.fromarray(v[k]) for k in (5, 7, 8, 10, 11)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default="A_,B_")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = sorted(p.name for p in INP.iterdir() if p.name.startswith(tuple(a.only.split(","))))
    todo = [p for p in pairs if not (OUT / f"{p}__cos_s{a.seed}.npz").exists()]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    from cosmos_guardrail import CosmosSafetyChecker
    from diffusers import Cosmos2_5_PredictBasePipeline
    # the full guardrail stays on; it is pointed at NVIDIA's current guardrail repo (same blocklist / face-blur / safety-filter
    # layout), the one the user accepted on 2026-11-05; the package default nvidia/Cosmos-1.0-Guardrail is not accessible to us
    class Checker(CosmosSafetyChecker):  # cosmos_guardrail 0.3.2 lacks the .device / .dtype the diffusers pipeline reads
        @property
        def device(self):  # its sub-models are not registered parameters; the run is always on cuda in bf16
            return torch.device("cuda")

        @property
        def dtype(self):
            return torch.bfloat16
    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                         safety_checker=Checker("nvidia/Cosmos-Guardrail1")).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for p in todo:
        dst = OUT / f"{p}__cos_s{a.seed}.npz"
        if dst.exists() or not claim(dst):
            continue
        t0 = time.time()
        prompt = (INP / p / "prompt.txt").read_text().strip() + TAIL
        vid = pipe(video=cond_frames(p), prompt=prompt, negative_prompt=NEG, num_frames=93, num_latent_conditional_frames=2,
                   generator=torch.Generator("cuda").manual_seed(a.seed), output_type="np").frames[0]
        vid = (np.asarray(vid) * 255).round().clip(0, 255).astype(np.uint8) if np.asarray(vid).dtype != np.uint8 else np.asarray(vid)
        win = read(INP / p / ("src.mp4" if p.startswith("A_") else "none.mp4"))
        out = []
        for k in range(96):
            f = win[k] if k <= 11 else vid[min(len(vid) - 1, int(round(4 + (k - 11) / 1.5)))]
            out.append(np.asarray(Image.fromarray(f).resize((640, 360), Image.BILINEAR)))
        np.savez_compressed(str(dst)[:-4] + ".tmp.npz", gen=np.stack(out), cosmos_raw_frames=len(vid), t_e=8, pinned_frames=12)
        Path(str(dst)[:-4] + ".tmp.npz").rename(dst)
        print(p, "cosmos", vid.shape, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
