"""Null removals: run MiniMax-Remover on the source clip with the mask written by pipeline.py.

    python -m video_edit.remove --src clip.mp4 --mask out/remover_mask.npz --out out/result.mp4 \
        --repo third_party/MiniMax-Remover --weights weights/minimax-remover

--repo is a checkout of the MiniMax-Remover repository (it provides the pipeline and transformer classes)."""
import argparse
import sys

import numpy as np
import torch
from PIL import Image

from .videoio import read_video, write_video

WIDTH, HEIGHT, FRAMES = 832, 480, 81


def load_mask(path):
    data = np.load(path)
    frames, h, w = data["shape"]
    return np.unpackbits(data["mask"], axis=1)[:, : h * w].reshape(frames, h, w).astype(bool)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sys.path.insert(0, args.repo)
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import UniPCMultistepScheduler
    from pipeline_minimax_remover import Minimax_Remover_Pipeline
    from transformer_minimax_remover import Transformer3DModel

    half = torch.float16
    pipe = Minimax_Remover_Pipeline(
        transformer=Transformer3DModel.from_pretrained(f"{args.weights}/transformer", torch_dtype=half),
        vae=AutoencoderKLWan.from_pretrained(f"{args.weights}/vae", torch_dtype=half),
        scheduler=UniPCMultistepScheduler.from_pretrained(f"{args.weights}/scheduler")).to("cuda")

    src = read_video(args.src)
    mask = load_mask(args.mask)
    picked = np.round(np.linspace(0, len(src) - 1, FRAMES)).astype(int)
    images = np.stack([np.asarray(Image.fromarray(src[k]).resize((WIDTH, HEIGHT), Image.BICUBIC)) for k in picked])
    masks = np.stack([np.asarray(Image.fromarray(mask[k].astype(np.uint8) * 255).resize((WIDTH, HEIGHT), Image.NEAREST)) > 127
                      for k in picked])
    frames = pipe(images=torch.from_numpy(images).float() / 127.5 - 1.0,
                  masks=torch.from_numpy(masks[..., None].astype(np.float32)),
                  num_frames=FRAMES, height=HEIGHT, width=WIDTH, num_inference_steps=12, iterations=6,
                  generator=torch.Generator("cuda").manual_seed(args.seed)).frames[0]
    video = (np.asarray(frames) * 255).round().clip(0, 255).astype(np.uint8)
    # back to the frame count and size of the source
    index = np.round(np.arange(len(src)) * (FRAMES - 1) / (len(src) - 1)).astype(int)
    size = (src.shape[2], src.shape[1])
    write_video(args.out, np.stack([np.asarray(Image.fromarray(video[i]).resize(size, Image.BILINEAR)) for i in index]))


if __name__ == "__main__":
    main()
