"""Round 64 baseline EffectErase (FudanCVL/EffectErase, CVPR 2026 Highlight; LoRA on Wan2.1-Fun-1.3B-InP, CC BY-NC 4.0),
the newest open-source remover that also erases an object's effects (shadows, reflections, deformation). Run as its
test script does (examples/remove_wan/infer_remove_wan.py: 81 frames, 832x480, 50 steps, cfg 1, lora alpha 1) on the
round-51/57 removal edits with the same mask MiniMax-Remover got in round 57 (r51_common.removal_masks, dil 0: edit
region OR the removed object's SAM 2 track). 3 seeds (r51 SEEDS). -> runs/r51/effecterase/<id>__s<seed>.npz (r51_common.save).
Usage (GPU): env PYTHONPATH=<effecterase_pydeps>:<repo> cosmos25/bin/python r64_effecterase.py"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

REPO = Path("/path/to/baselines/EffectErase")
WAN = REPO / "Wan-AI/Wan2.1-Fun-1.3B-InP"
W, H, NF = 832, 480, 81


def write_mp4(path, frames, fps=24):
    import imageio.v2 as iio
    iio.mimwrite(str(path), list(frames), fps=fps, quality=9, macro_block_size=16)


def main():
    d, todo, its = C.todo("effecterase")
    todo = [(i, s) for i, s in todo if its[i]["kind"] == "remove"]
    print("todo", len(todo), flush=True)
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
        fr = np.stack([np.asarray(Image.fromarray(src[k]).resize((W, H), Image.BICUBIC)) for k in idx])
        mk = np.stack([np.asarray(Image.fromarray(m[k].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) for k in idx])
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            fp, mp, op = Path(td) / "fg_bg.mp4", Path(td) / "mask.mp4", Path(td) / "out.mp4"
            write_mp4(fp, fr)
            write_mp4(mp, np.repeat(mk[..., None], 3, -1))
            cmd = [sys.executable, "examples/remove_wan/infer_remove_wan.py", "--fg_bg_path", str(fp), "--mask_path", str(mp),
                   "--output_path", str(op), "--seed", str(s), "--num_frames", str(NF), "--height", str(H), "--width", str(W),
                   "--text_encoder_path", str(WAN / "models_t5_umt5-xxl-enc-bf16.pth"), "--vae_path", str(WAN / "Wan2.1_VAE.pth"),
                   "--dit_path", str(WAN / "diffusion_pytorch_model.safetensors"),
                   "--image_encoder_path", str(WAN / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"),
                   "--pretrained_lora_path", str(REPO / "EffectErase.ckpt")]
            r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, env=dict(os.environ))
            if r.returncode != 0 or not op.exists():
                print(i, s, "FAILED", r.stderr[-1500:], flush=True)
                Path(str(dst) + ".claim").unlink(missing_ok=True)
                continue
            vid = C.read(op)
        C.save(dst, vid, len(vid))
        print(i, s, "effecterase", vid.shape, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
