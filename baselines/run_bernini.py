"""Round 67 baseline Bernini (ByteDance/Bernini, arXiv 2605.22344, Apache-2.0; full pipeline = Qwen2.5-VL-7B semantic
planner + Wan2.2-T2V-A14B renderer, checkpoint ByteDance/Bernini-Diffusers v1; OpenVE-Bench 4.03 self-reported).
Run as its scripts/bernini/run_v2v.sh (removals, task v2v) and run_rv2v.sh (inserts, task rv2v with the added object's
crop from our edited frame 11 as the reference image, the crop Kiwi got), every sampling argument copied from those
scripts; one process, single GPU (infer_single_gpu.py path, the pipeline offloads stages itself). No prompt enhancer.
Source: the 4 s window 96 -> 81 evenly spaced frames written at 16 fps (so its 16-fps sampler keeps all 81), 960x544
(its max_image_size 848 -> 848x480 output). Prompt: common.instruction(v). All 27 edits x 3 seeds
-> runs/r51/bernini/<id>__s<seed>.npz (common.save). Copies split by claims.
Memory (not a sampling change): the single-GPU path builds the whole model in host RAM (bf16 ~90 GB; pool allocations
have 100 GB), so BerniniModel is loaded with device_map cuda:0 (bf16, the dtype its submodules are built in) and every
stage stays on the GPU (its .to("cpu") offloads are skipped), ~90 GB of weights on one GPU.
Usage (GPU): venvs/bernini/bin/python run_bernini.py  [R67_MAX=n: stop after n clips; R67_SEEDS='42' default]"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

REPO = Path(os.environ["BASELINES_ROOT"]) / "Bernini"
CFG = REPO / "ByteDance/Bernini-Diffusers"
IN = C.R / "runs/r67/bernini_in"
NEG = ("vivid tones, overexposed, static, blurry details, subtitles, style, artwork, painting, image, motionless, overall "
       "grayish, worst quality, low quality, JPEG compression artifacts, ugly, incomplete, extra fingers, poorly drawn hands, "
       "poorly drawn face, deformed, disfigured, malformed limbs, fused fingers, still frame, cluttered background, three "
       "legs, too many people in the background, walking backwards")
V2V = ["--use_unipc", "--use_src_tgt_id", "--num_frames", "81", "--max_image_size", "848", "--num_inference_steps", "40",
       "--flow_shift", "5.0", "--height", "0", "--width", "0", "--fps", "16", "--omega_txt", "4", "--omega_tgt", "0.5",
       "--omega_img", "1.25", "--omega_vid", "1.25", "--omega_scale", "0.75", "--vit_denoising_step", "5",
       "--vit_txt_cfg", "1.2", "--vit_img_cfg", "1.0", "--guidance_mode", "vae_txt_vit_wapg",
       "--system_prompt", "You are a helpful assistant specialized in video editing.", "--neg_prompt", NEG]
RV2V = ["--num_frames", "81", "--max_image_size", "848", "--num_inference_steps", "40", "--flow_shift", "5.0",
        "--fps", "16", "--height", "0", "--width", "0", "--omega_txt", "4", "--omega_tgt", "1.5", "--omega_img", "3",
        "--omega_vid", "0.75", "--omega_scale", "0.75", "--vit_denoising_step", "5", "--vit_txt_cfg", "1.2",
        "--vit_img_cfg", "1.0", "--guidance_mode", "rv2v_wapg"]


def write_mp4(path, frames, fps=16):
    import imageio.v2 as iio
    iio.mimwrite(str(path), list(frames), fps=fps, quality=9, macro_block_size=16)


def inputs(i, v):
    IN.mkdir(parents=True, exist_ok=True)
    vp, rp = IN / f"{i}.mp4", IN / f"{i}_ref.png"
    if not vp.exists():
        src = C.src(v)
        write_mp4(str(vp) + ".tmp.mp4", src[np.round(np.linspace(0, 95, 81)).astype(int)])
        os.rename(str(vp) + ".tmp.mp4", vp)
    ref = C.ref_crop(v)
    if ref is not None and not rp.exists():
        ref.save(rp)
    return str(vp), (str(rp) if ref is not None else None)


def main():
    d, todo, its = C.todo("bernini")
    seeds = [int(x) for x in os.environ.get("R67_SEEDS", "42").split()]   # amendment 11-13: seed 42 first, 2-3 later
    todo = [(i, s) for i, s in todo if s in seeds]
    print("todo", len(todo), "seeds", seeds, flush=True)
    if not todo:
        return
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    import torch
    from bernini.cli import add_common_args, build_pipeline, generation_kwargs, resolve_system_prompt, setup_logging
    setup_logging()

    def parse(extra, s):
        p = argparse.ArgumentParser()
        add_common_args(p)
        return p.parse_args(["--config", str(CFG), "--seed", str(s)] + extra)

    import resource
    from bernini.models import BerniniModel
    orig = BerniniModel.from_pretrained.__func__

    def to_gpu(cls, *a, **k):
        k.setdefault("torch_dtype", torch.bfloat16)
        k.setdefault("device_map", "cuda:0")
        k.setdefault("low_cpu_mem_usage", True)
        return orig(cls, *a, **k)
    BerniniModel.from_pretrained = classmethod(to_gpu)

    def pin(m):
        """keep module m on the GPU: ignore .to('cpu') (dtype moves still apply)"""
        if m is None:
            return
        base = torch.nn.Module.to

        def to(*a, **k):
            dev = k.get("device", a[0] if a and not isinstance(a[0], torch.dtype) else None)
            if dev is not None and str(dev) == "cpu":
                return m
            return base(m, *a, **k)
        m.to = to

    a0 = parse(V2V, 42)
    torch.cuda.set_device(0)
    t0 = time.time()
    pipe = build_pipeline(a0, torch.device("cuda:0"))
    pipe.vae.to("cuda:0")
    mdl = pipe.model
    for m in (pipe.vae, mdl, mdl.mllm, getattr(mdl, "connector", None), getattr(mdl, "vit_decoder", None),
              getattr(mdl, "t5_text_encoder", None), mdl.diff_dec, getattr(mdl, "diff_dec_low", None),
              getattr(mdl.diff_dec, "transformer", None), getattr(mdl.diff_dec, "transformer_2", None)):
        pin(m)
    devs = {}
    for n, p_ in mdl.named_parameters():
        devs[(str(p_.device), str(p_.dtype))] = devs.get((str(p_.device), str(p_.dtype)), 0) + p_.numel()
    print("loaded", f"{time.time() - t0:.0f} s", {f"{k[0]}/{k[1]}": f"{v / 1e9:.2f}B" for k, v in devs.items()},
          f"gpu {torch.cuda.memory_allocated() / 2**30:.1f} GiB", f"maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB",
          flush=True)
    nmax = int(os.environ.get("R67_MAX", "0"))
    done = 0
    for i, s in todo:
        dst = d / f"{i}__s{s}.npz"
        if dst.exists() or not C.claim(dst):
            continue
        v = its[i]
        t0 = time.time()
        vp, rp = inputs(i, v)
        task = "rv2v" if v["kind"] == "insert" else "v2v"
        a = parse(RV2V if task == "rv2v" else V2V, s)
        out = IN / f"{i}__s{s}_out.mp4"
        pipe(task, C.instruction(v), video=vp, image=None, images=[rp] if task == "rv2v" else None,
             output_path=str(out), system_prompt=resolve_system_prompt({"task_type": task}, a), **generation_kwargs(a))
        vid = C.read(out)
        C.save(dst, vid, len(vid))
        out.unlink(missing_ok=True)
        print(i, s, "bernini", task, vid.shape, C.instruction(v), f"{time.time() - t0:.0f} s",
              f"gpu peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
              f"maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB", flush=True)
        done += 1
        if nmax and done >= nmax:
            break


if __name__ == "__main__":
    main()
