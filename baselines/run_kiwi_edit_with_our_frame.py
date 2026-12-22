"""Round 142 arm K+F (pre-registered d6ffb82): Kiwi-Edit (instruct-reference, round-52 settings: 81-frame source window,
the same instruction, 960x544, 50 steps, guidance 5, seed 42) with the Qwen-Image edited frame 11 (object already placed,
the image our paste takes the object from) as ref_image instead of None. 64 moving-camera additions (round 58f 30 +
round 69 34). -> runs/r142/KF/<vid>.npz (gen 81 x 544 x 960 x 3). Copies split by claims."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
R = Path(os.environ["PROJECT_ROOT"])
OUT = R / "runs/r142/KF"


def items():
    for b in ("runs/r58f", "runs/r69/add"):
        for k, v in sorted(json.load(open(R / b / "items.json")).items()):
            yield k, v, R / b


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = None
    for vid, v, base in items():
        dst = OUT / f"{vid}.npz"
        claim = Path(str(dst) + ".claim")
        if dst.exists():
            continue
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        if pipe is None:
            from diffusers import DiffusionPipeline
            pipe = DiffusionPipeline.from_pretrained(str(R / "weights/kiwi-edit-5b-instruct-reference-diffusers"),
                                                     trust_remote_code=True)
            pipe.to("cuda", dtype=torch.bfloat16)
        t0 = time.time()
        src = np.load(base / "src" / f"{vid}.npy")
        frames = [Image.fromarray(f) for f in src]
        ref = Image.open(base / "qedit" / f"{vid}.png").convert("RGB").resize((960, 544))
        out = pipe(prompt=v["prompt"], source_video=frames, ref_image=[ref], height=544, width=960, num_frames=81,
                   num_inference_steps=50, guidance_scale=5.0, seed=42, tiled=True)
        vid_np = np.stack([np.asarray(f.convert("RGB")) if isinstance(f, Image.Image) else
                           (np.asarray(f) * (255 if np.asarray(f).max() <= 1.0 else 1)).round().clip(0, 255).astype(np.uint8)
                           for f in out])
        np.savez_compressed(dst, gen=vid_np)
        claim.unlink(missing_ok=True)
        print(vid, "K+F", vid_np.shape, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
