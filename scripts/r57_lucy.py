"""Round 57 baseline Lucy-Edit-Dev (decart-ai/Lucy-Edit-Dev, 5B instruction video editor, diffusers LucyEditPipeline),
run as its model card does: the source window (96 -> 81 frames, 832x480), the instruction from the edit words, the
model card's negative prompt, guidance 5, 50 steps, seed. All 27 edits.
-> runs/r51/lucy/<id>__s<seed>.npz (r51_common.save). Copies split by claims. Usage (venv cosmos25)."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

W, H, NF = 832, 480, 81
NEG = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, "
       "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly "
       "drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many "
       "people in the background, walking backwards")


def main():
    d, todo, its = C.todo("lucy")
    print("todo", len(todo), flush=True)
    if not todo:
        return
    from diffusers import AutoencoderKLWan, LucyEditPipeline
    path = str(C.R / "weights/Lucy-Edit-Dev")
    vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32)
    pipe = LucyEditPipeline.from_pretrained(path, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for i, s in todo:
        dst = d / f"{i}__s{s}.npz"
        if dst.exists() or not C.claim(dst):
            continue
        t0 = time.time()
        v = its[i]
        src = C.src(v)
        frames = [Image.fromarray(src[k]).resize((W, H), Image.BICUBIC) for k in np.round(np.linspace(0, 95, NF)).astype(int)]
        out = pipe(prompt=C.instruction(v), video=frames, negative_prompt=NEG, height=H, width=W, num_frames=NF,
                   guidance_scale=5.0, num_inference_steps=50, generator=torch.Generator("cuda").manual_seed(s),
                   output_type="np").frames[0]
        vid = (np.asarray(out) * 255).round().clip(0, 255).astype(np.uint8)
        C.save(dst, vid, len(vid))
        print(i, s, "lucy", vid.shape, C.instruction(v), f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
