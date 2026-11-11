"""Round 57 baseline MiniMax-Remover (zibojia/minimax-remover, CC BY-NC 4.0), run as its test script does: the source
window (96 -> 81 frames, 832x480, values in [-1, 1]) and the removed object's mask per frame (the round-51 SAM 2 track
mask, r51_common.removal_masks), 12 steps, mask dilation iterations 6, seed. Removals only.
-> runs/r51/minimax/<id>__s<seed>.npz (r51_common.save). Copies split by claims. Usage (venv cosmos25 + cv)."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

REPO = C.R / "third_party/MiniMax-Remover"
WTS = C.R / "weights/minimax-remover"
sys.path.insert(0, str(REPO))
W, H, NF = 832, 480, 81


def main():
    d, todo, its = C.todo("minimax")
    todo = [(i, s) for i, s in todo if its[i]["kind"] == "remove"]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import UniPCMultistepScheduler
    from pipeline_minimax_remover import Minimax_Remover_Pipeline
    from transformer_minimax_remover import Transformer3DModel
    pipe = Minimax_Remover_Pipeline(transformer=Transformer3DModel.from_pretrained(str(WTS / "transformer"), torch_dtype=torch.float16),
                                    vae=AutoencoderKLWan.from_pretrained(str(WTS / "vae"), torch_dtype=torch.float16),
                                    scheduler=UniPCMultistepScheduler.from_pretrained(str(WTS / "scheduler"))).to("cuda")
    for i, s in todo:
        dst = d / f"{i}__s{s}.npz"
        if dst.exists() or not C.claim(dst):
            continue
        v = its[i]
        m = C.removal_masks(i, v, dil=0)
        if m is None:
            Path(str(dst) + ".claim").unlink(missing_ok=True)
            continue
        t0 = time.time()
        idx = np.round(np.linspace(0, 95, NF)).astype(int)
        src = C.src(v)
        img = torch.from_numpy(np.stack([np.asarray(Image.fromarray(src[k]).resize((W, H), Image.BICUBIC)) for k in idx])).float() / 127.5 - 1.0
        msk = torch.from_numpy(np.stack([np.asarray(Image.fromarray(m[k].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
                                         for k in idx])[..., None].astype(np.float32))
        out = pipe(images=img, masks=msk, num_frames=NF, height=H, width=W, num_inference_steps=12,
                   generator=torch.Generator("cuda").manual_seed(s), iterations=6).frames[0]
        vid = (np.asarray(out) * 255).round().clip(0, 255).astype(np.uint8)
        C.save(dst, vid, len(vid))
        print(i, s, "minimax", vid.shape, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
