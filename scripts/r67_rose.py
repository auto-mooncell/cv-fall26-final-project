"""Round 67 baseline ROSE (Kunbyte-AI/ROSE, NeurIPS 2025, Apache-2.0; transformer fine-tuned from Wan2.1-Fun-1.3B-InP,
removes an object with its shadows / reflections / light). Built exactly as its inference.py (same configs/wan2.1/
wan_civitai.yaml, fp16, empty prompt, 50 steps, its default sample size 480x720 and pipeline defaults) except
video_length 81 (16n+1) and a seeded generator (inference.py passes none). Inputs: the source window 96 -> 81 frames
and the mask MiniMax-Remover / EffectErase got (r51_common.removal_masks, dil 0), passed to its get_video_and_mask as
frame lists. 12 removal edits x 3 seeds -> runs/r51/rose/<id>__s<seed>.npz (r51_common.save).
Usage (GPU): env PYTHONPATH=/path/to/venvs/effecterase_pydeps cosmos25/bin/python r67_rose.py"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

REPO = Path("/path/to/baselines/ROSE")
BASE = Path("/path/to/baselines/EffectErase/Wan-AI/Wan2.1-Fun-1.3B-InP")
TRF = REPO / "weights"
H, W, NF = 480, 720, 81


def build():
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    from diffusers import FlowMatchEulerDiscreteScheduler
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from rose.models import AutoencoderKLWan, CLIPModel, WanT5EncoderModel, WanTransformer3DModel
    from rose.pipeline import WanFunInpaintPipeline
    import inspect

    def filt(cls, kw):
        ok = set(inspect.signature(cls.__init__).parameters) - {"self", "cls"}
        return {k: v for k, v in kw.items() if k in ok}

    cfg = OmegaConf.load("configs/wan2.1/wan_civitai.yaml")
    tok = AutoTokenizer.from_pretrained(str(BASE / cfg["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")))
    te = WanT5EncoderModel.from_pretrained(str(BASE / cfg["text_encoder_kwargs"].get("text_encoder_subpath")),
                                           additional_kwargs=OmegaConf.to_container(cfg["text_encoder_kwargs"]),
                                           low_cpu_mem_usage=True)
    clip = CLIPModel.from_pretrained(str(BASE / cfg["image_encoder_kwargs"].get("image_encoder_subpath")))
    sch = FlowMatchEulerDiscreteScheduler(**filt(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(cfg["scheduler_kwargs"])))
    vae = AutoencoderKLWan.from_pretrained(str(BASE / cfg["vae_kwargs"].get("vae_subpath")),
                                           additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"]))
    trf = WanTransformer3DModel.from_pretrained(os.path.join(str(TRF), cfg["transformer_additional_kwargs"].get("transformer_subpath", "transformer")),
                                                transformer_additional_kwargs=OmegaConf.to_container(cfg["transformer_additional_kwargs"]))
    pipe = WanFunInpaintPipeline(vae=vae, text_encoder=te, tokenizer=tok, transformer=trf, scheduler=sch,
                                 clip_image_encoder=clip).to("cuda", torch.float16)
    return pipe


def to_thwc(res):
    a = res.detach().float().cpu().numpy() if torch.is_tensor(res) else np.asarray(res, dtype=np.float32)
    a = a[0]                                   # (C, T, H, W) per save_videos_grid
    if a.shape[0] == 3:
        a = a.transpose(1, 2, 3, 0)
    if a.max() <= 1.5:
        a = a * 255
    return a.round().clip(0, 255).astype(np.uint8)


def main():
    d, todo, its = C.todo("rose")
    todo = [(i, s) for i, s in todo if its[i]["kind"] == "remove"]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    pipe = build()
    from rose.utils.utils import get_video_and_mask
    idx = np.round(np.linspace(0, 95, NF)).astype(int)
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
        src = C.src(v)
        fr = [np.asarray(Image.fromarray(src[k]).resize((W, H), Image.BICUBIC)) for k in idx]
        mk = [np.asarray(Image.fromarray(m[k].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) for k in idx]
        vid_t, mask_t, _, _ = get_video_and_mask(input_video_path=fr, video_length=NF, sample_size=[H, W], input_mask_path=mk)
        with torch.no_grad():
            res = pipe(prompt="", video=vid_t, mask_video=mask_t, num_frames=NF, num_inference_steps=50,
                       generator=torch.Generator("cuda").manual_seed(s)).videos
        vid = to_thwc(res)
        C.save(dst, vid, len(vid))
        print(i, s, "rose", vid.shape, f"mask {float(np.mean(mk) / 255):.3f}", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
