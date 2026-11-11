"""Round 52 arm B: region regeneration. The source window (81 frames, 832x480); mask = the SAM 2 edit-region track
(runs/r52/tracks, dilated 15 px), white = regenerate; inside the mask the source is grey; text = the Qwen3-VL caption of
the edited video; adds: the added object's crop from the Qwen-Image edit of frame 11 as reference image. Outside the
mask the output is then replaced by the source pixel for pixel (the layer's "reuse the source outside the edit").
VACE-14B, seed 42. -> runs/r52/B/<vid>.npz (81 x 544 x 960). Copies split by claims. Usage (venv cosmos25 + cv)."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402
import r51_common as C51  # noqa: E402  (unpack)
import r51_vace as V  # noqa: E402  (MODEL, NEG)

W, H = 832, 480


def region(vid, dil=15):
    import cv2
    m = C51.unpack(np.load(C.O / "tracks" / f"{vid}.npz")["mask"])
    k = np.ones((2 * dil + 1, 2 * dil + 1), np.uint8)
    return np.stack([cv2.dilate(cv2.resize(f.astype(np.uint8), (C.W, C.H), interpolation=cv2.INTER_NEAREST), k) > 0
                     for f in m])


def main():
    d = C.O / "B"
    d.mkdir(parents=True, exist_ok=True)
    its, vl = C.items(), json.load(open(C.O / "vlm.json"))
    pipe = None
    for vid, v in its.items():
        dst = d / f"{vid}.npz"
        if os.environ.get("R52_VACE_CATS") and v["cat"] not in os.environ["R52_VACE_CATS"].split(","):
            continue  # round 58: B is needed only for the adds (arm A pins it)
        if dst.exists() or not (C.O / "tracks" / f"{vid}.npz").exists() or not C.claim(dst):
            continue
        if pipe is None:
            from diffusers import AutoencoderKLWan, WanVACEPipeline
            vae = AutoencoderKLWan.from_pretrained(str(V.MODEL), subfolder="vae", torch_dtype=torch.float32)
            pipe = WanVACEPipeline.from_pretrained(str(V.MODEL), vae=vae, torch_dtype=torch.bfloat16).to("cuda")
            pipe.set_progress_bar_config(disable=True)
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        s, m = C.src(vid), region(vid)
        video, mask = [], []
        for k in range(C.NF):
            mk = np.asarray(Image.fromarray(m[k].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
            f = np.asarray(Image.fromarray(s[k]).resize((W, H), Image.BICUBIC)).copy()
            f[mk] = 128
            video.append(Image.fromarray(f))
            mask.append(Image.fromarray(mk.astype(np.uint8) * 255))
        kw = {}
        if v["cat"] == "local_add":
            ed = np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB"))
            x0, y0, x1, y1 = vl[vid]["add_bbox"]            # the added object's box on the edited frame (Qwen3-VL)
            kw["reference_images"] = [Image.fromarray(ed[max(0, y0 - 12):y1 + 12, max(0, x0 - 12):x1 + 12])]
        out = pipe(video=video, mask=mask, prompt=vl[vid]["caption"], negative_prompt=V.NEG, height=H, width=W,
                   num_frames=C.NF, generator=torch.Generator("cuda").manual_seed(42), output_type="np", **kw).frames[0]
        g = np.stack([np.asarray(Image.fromarray((np.asarray(f) * 255).round().clip(0, 255).astype(np.uint8)).resize(
            (C.W, C.H), Image.BICUBIC)) for f in out])
        g = np.where(m[..., None], g, s)                      # outside the edit region: the source, pixel for pixel
        C.save(dst, g)
        json.dump({"sec": round(time.time() - t0, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)},
                  open(str(dst)[:-4] + ".cost.json", "w"))
        print(vid, "B", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
