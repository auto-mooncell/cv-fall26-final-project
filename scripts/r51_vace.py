"""Round 51 baseline VACE (Wan2.1-VACE-14B, diffusers), mask video-to-video editing as intended for adding / removing an
object: the original 4 s window (96 -> 81 frames, 832x480); mask = the edit region (r51_common.edit_masks, dilated 15 px)
in every frame, white = regenerate; text = the item's state line (the S prompt, which describes the edited scene) with
Wan's standard negative prompt; for inserts the added object's crop as reference image. Inside the mask the source is
grey, as VACE expects. -> runs/r51/vace/<id>__s<seed>.npz. Copies split work by claim files."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

MODEL = C.R / "weights/Wan2.1-VACE-14B-diffusers"
NEG = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, "
       "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly "
       "drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many "
       "people in the background, walking backwards")
W, H, NF = 832, 480, 81


def main():
    d, todo, its = C.todo("vace")
    print("todo", len(todo), flush=True)
    if not todo:
        return
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    vae = AutoencoderKLWan.from_pretrained(str(MODEL), subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(str(MODEL), vae=vae, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for i, s in todo:
        dst = d / f"{i}__s{s}.npz"
        if dst.exists() or not C.claim(dst):
            continue
        v = its[i]
        m = C.removal_masks(i, v) if v["kind"] == "remove" else C.edit_masks(v)
        if m is None:                      # removal whose object track is not ready yet: leave it for a later pass
            Path(str(dst) + ".claim").unlink(missing_ok=True)
            continue
        t0 = time.time()
        src = C.src(v)
        idx = np.round(np.linspace(0, 95, NF)).astype(int)
        video, mask = [], []
        for k in idx:
            mk = np.asarray(Image.fromarray(m[k].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
            f = np.asarray(Image.fromarray(src[k]).resize((W, H), Image.BICUBIC)).copy()
            f[mk] = 128
            video.append(Image.fromarray(f))
            mask.append(Image.fromarray(mk.astype(np.uint8) * 255))
        ref = C.ref_crop(v)
        kw = {"reference_images": [ref]} if ref is not None else {}
        out = pipe(video=video, mask=mask, prompt=v["state"], negative_prompt=NEG, height=H, width=W, num_frames=NF,
                   generator=torch.Generator("cuda").manual_seed(s), output_type="np", **kw).frames[0]
        vid = (np.asarray(out) * 255).round().clip(0, 255).astype(np.uint8)
        C.save(dst, vid, len(vid))
        print(i, s, "vace", vid.shape, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
