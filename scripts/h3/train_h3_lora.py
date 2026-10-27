"""Round 20 E8: LoRA on MiniMax H3 for zone-masked editing, the H3 counterpart of src/train_vace_lora.py --mask-mode zone.

Per sample (latents from h3_encode.py): rows outside the zone hold the cond latents pinned at t = 0.999 (as h3_edit.py
generates); zone rows are noised along H3's flow path, x_t = t x0 + (1 - t) n with x0 = target, t = 1 - sigma and
sigma drawn as in the VDN trainer (video shift 12, uniform u), and the loss is the MSE of the data-ward velocity
x0 - n on zone rows only. Audio rows (H3 generates sound jointly) carry zero latents noised at the paired audio t and
get no loss. LoRA r128 / alpha 128 on attn to_q / to_k / to_v / to_out.0 of the 50 blocks (the VACE recipe's choice),
AdamW 1e-4, gradient checkpointing, DDP over the GPUs, pools mixed by --mix, effective batch = world * accum.
Resumes from the newest OUT/lora_step* (optimiser state not restored, as train_vace_lora.py); saves are atomic (tmp + rename).
Usage (torchrun, venv sgr_vdn_h3): train_h3_lora.py --lat-dir A B --mix 0.5 0.5 --out DIR --steps N [--accum 4]"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).parent))
import h3_edit as H  # noqa: E402
from diffusers import MiniMaxH3Transformer3DModel  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep, patchify_video_latents  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (  # noqa: E402
    MINIMAX_H3_AUDIO_CHANNELS as AUDIO_CHANNELS, MINIMAX_H3_AUDIO_TAG as AUDIO_TAG, MINIMAX_H3_VIDEO_TAG as VIDEO_TAG,
    audio_latent_num_frames)
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402

VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
TARGETS = r".*transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0)"


def sigmas(rng):
    u = max(rng.random(), 1e-4)
    return VIDEO_SHIFT * u / (1 + (VIDEO_SHIFT - 1) * u), AUDIO_SHIFT * u / (1 + (AUDIO_SHIFT - 1) * u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat-dir", nargs="+", type=Path, required=True)
    ap.add_argument("--mix", nargs="+", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--prompt", type=Path, default=H.R / "runs/h3/prompt_physics.pt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
    torch.cuda.set_device(dev)
    pools = [sorted(d.glob("pair_*.npz")) for d in a.lat_dir]
    mix = a.mix or [1.0 / len(pools)] * len(pools)
    if rank == 0:
        print("train pools:", {d.name: (len(p), m) for d, p, m in zip(a.lat_dir, pools, mix)}, flush=True)

    tr = MiniMaxH3Transformer3DModel.from_pretrained(H.BASE, subfolder="transformer", torch_dtype=torch.bfloat16)
    tr.requires_grad_(False)
    tr.enable_gradient_checkpointing()
    a.out.mkdir(parents=True, exist_ok=True)
    done = sorted(a.out.glob("lora_step*"), key=lambda p: int(p.name[9:]))
    start = 0
    if done:
        tr = PeftModel.from_pretrained(tr, done[-1], is_trainable=True)
        start = int(done[-1].name[9:])
        if rank == 0:
            print(f"resumed from {done[-1].name}", flush=True)
    else:
        tr = get_peft_model(tr, LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights=True, target_modules=TARGETS))
    tr.to(dev).train()
    params = [p for p in tr.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    if rank == 0:
        print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M, world {world}, accum {a.accum}, "
              f"effective batch {world * a.accum}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    p = torch.load(a.prompt, map_location="cpu", weights_only=True)
    emb, tags = p["prompt_embeds"].to(dev, torch.bfloat16), p["text_token_tags"]
    rng = random.Random(a.seed * 1000 + rank * 7919 + start)
    g = torch.Generator(dev).manual_seed(a.seed * 1000 + rank + start)
    layout_cache = {}
    log = open(a.out / "train_log.jsonl", "a") if rank == 0 else None
    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        tot = 0.0
        for _ in range(a.accum):
            pool = rng.choices(pools, weights=mix)[0]
            d = np.load(rng.choice(pool))
            x0 = torch.from_numpy(d["target"]).to(dev, torch.float32)[None]
            c = torch.from_numpy(d["cond"]).to(dev, torch.float32)[None]
            gen = torch.from_numpy(d["gen"]).to(dev)
            L = x0.shape[2]
            n_audio = audio_latent_num_frames((L - 2) // 5 * 17 + 5)  # 5 n + 2 latents <- 17 n + 5 frames
            if L not in layout_cache:
                lay = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
                    tags, L, H.LH, H.LW, n_audio, H.PATCH, AUDIO_CHANNELS, AUDIO_TAG, VIDEO_TAG, keyframe_anchors=())
                layout_cache[L] = tuple(x.to(dev) if torch.is_tensor(x) else x for x in lay)
            pos, ttags, vid_idx, aud_idx, txt_idx, _, _ = layout_cache[L]
            s_v, s_a = sigmas(rng)
            t_v, t_a = 1.0 - s_v, 1.0 - s_a
            n = torch.randn(x0.shape, generator=g, device=dev)
            rows = patchify_video_latents(t_v * x0 + (1 - t_v) * n, H.PATCH)
            pinned = patchify_video_latents(H.PIN_T * c + (1 - H.PIN_T) * torch.randn(c.shape, generator=g, device=dev), H.PATCH)
            rows[~gen] = pinned[~gen]
            target = patchify_video_latents(x0 - n, H.PATCH)
            audio = (1 - t_a) * torch.randn((n_audio * AUDIO_CHANNELS, 32), generator=g, device=dev)
            rt = torch.full((pos.shape[0],), t_v, dtype=torch.float32, device=dev)
            rt[vid_idx[~gen]] = max(t_v, H.PIN_T)
            rt[aud_idx] = t_a
            ts, ti = torch.unique(rt, sorted=True, return_inverse=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v, _ = tr(hidden_states=rows[None].bfloat16(), audio_hidden_states=audio[None].bfloat16(),
                          encoder_hidden_states=emb[None], timestep=ts, timestep_indices=ti, token_tags=ttags,
                          position_ids=pos, video_indices=vid_idx, audio_indices=aud_idx, text_indices=txt_idx,
                          return_dict=False)
            loss = ((v[0].float() - target) ** 2)[gen].mean() if gen.any() else v.sum() * 0
            (loss / a.accum).backward()
            tot += float(loss) / a.accum
        for q in params:
            if q.grad is not None:
                dist.all_reduce(q.grad, op=dist.ReduceOp.AVG)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        if rank == 0:
            log.write(json.dumps({"step": step, "loss": round(tot, 5), "grad_norm": round(gn, 4), "sigma": round(s_v, 3),
                                  "sec": round(time.time() - t0, 1)}) + "\n")
            log.flush()
            if step % a.save_every == 0 or step == a.steps:
                tmp = a.out / f".tmp_lora_step{step}"  # rename after the write: a killed save never looks complete
                tr.save_pretrained(tmp)
                tmp.rename(a.out / f"lora_step{step}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
