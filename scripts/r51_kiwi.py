"""Round 51 baseline Kiwi-Edit (showlab, kiwi-edit-5b-instruct-reference-diffusers, MIT), run as its demo does: the
original 4 s window (96 frames -> 81 evenly spaced), the instruction from the item's edit words ("Add ..." / "Remove ..."),
for inserts the added object's crop from our edited frame 11 as reference image; 960x544, 50 steps, guidance 5, seed.
-> runs/r51/kiwi/<id>__s<seed>.npz (r51_common.save). Copies split work by claim files."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

MODEL = C.R / "weights/kiwi-edit-5b-instruct-reference-diffusers"


def main():
    d, todo, its = C.todo("kiwi")
    print("todo", len(todo), flush=True)
    if not todo:
        return
    from diffusers import DiffusionPipeline
    pipe = DiffusionPipeline.from_pretrained(str(MODEL), trust_remote_code=True)
    pipe.to("cuda", dtype=torch.bfloat16)
    for i, s in todo:
        dst = d / f"{i}__s{s}.npz"
        if dst.exists() or not C.claim(dst):
            continue
        t0 = time.time()
        v = its[i]
        src = C.src(v)
        idx = np.round(np.linspace(0, 95, 81)).astype(int)
        frames = [Image.fromarray(src[k]) for k in idx]
        ref = C.ref_crop(v)
        out = pipe(prompt=C.instruction(v), source_video=frames, ref_image=[ref] if ref is not None else None,
                   height=544, width=960, num_frames=81, num_inference_steps=50, guidance_scale=5.0, seed=s, tiled=True)
        vid = np.stack([np.asarray(f.convert("RGB")) if isinstance(f, Image.Image) else
                        (np.asarray(f) * (255 if np.asarray(f).max() <= 1.0 else 1)).round().clip(0, 255).astype(np.uint8)
                        for f in out])
        C.save(dst, vid, len(vid))
        print(i, s, "kiwi", vid.shape, C.instruction(v), f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
