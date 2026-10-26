"""LoRA SFT of Wan2.1-VACE-1.3B on paired insertion data (smoke test).

Conditioning follows the VACE inference path exactly: the naive-paste video `cond` with mask = 1 for
frames >= t_e (0 before) goes through pipe.prepare_video_latents (inactive = video*(1-mask),
reactive = video*mask) and pipe.prepare_masks, concatenated to the 96-channel VACE context. The target
is the physically consistent counterfactual video. Flow-matching loss: x_t = (1-s) x0 + s eps,
predict v = eps - x0, with s from a shifted uniform (shift 3, as for 480p inference).

At the end it generates validation samples (seen kinds and the held-out kind) and reports, on frames
>= t_e, PSNR(generated, target) next to PSNR(cond, target): the naive paste is the no-consequence
reference the model must beat.

Round 7 (after the end-to-end diagnosis, EXPERIMENTS.md 2026-10-21: every checkpoint prefers copying the source future):
--future-dropout p : with probability p the conditioning video is greyed inside the zone from t_e + 2 on, so the
                     source future is not available to copy (the target is unchanged).
--dpo beta         : adds a Diffusion-DPO term with the target as the preferred and the no-consequence copy (x0 = cond)
                     as the rejected sample, same noise / sigma, reference = the frozen base (adapters disabled):
                     -log sigmoid(-beta * ((L_t - L_t_ref) - (L_c - L_c_ref))), errors averaged over zone latents.
Round 20: --keep-insert with --future-dropout greys only the source future (KineMask / VideoPhysEdit: the editor must
not see the source motion after t_e in the region it regenerates), keeping the inserted object visible.
Round 8 (scaled run): launched with torchrun, each rank holds a full pipeline on its GPU, samples its own pairs
(seed + rank) and accumulates --accum samples; LoRA gradients are averaged across ranks with all_reduce before
every optimiser step (identical initialisation on all ranks, so the weights stay in sync). Effective batch =
world_size x accum. Rank 0 logs and saves.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import WanVACEPipeline
from diffusers.utils import export_to_video
from peft import LoraConfig
from PIL import Image

PROMPT = ("A realistic physics video. A new object is placed in the scene; the other objects keep their "
          "original motion until they reach it, then collide with it or are blocked by it.")


def load_pair(path: Path):
    d = np.load(path)
    t_e = int(d["t_e"])
    meta = json.loads(bytes(d["meta"]).decode())
    return d["cond"], d["target"], d["source"], t_e, meta


def to_video_tensor(frames: np.ndarray, device, dtype):
    x = torch.from_numpy(frames).to(device=device, dtype=torch.float32) / 127.5 - 1.0  # T H W C
    return x.permute(3, 0, 1, 2).unsqueeze(0).to(dtype)  # 1 C T H W


def mask_tensor(t_e: int, shape, device, dtype):
    _, _, t, h, w = shape
    m = torch.zeros(1, 1, t, h, w, device=device, dtype=dtype)
    m[:, :, t_e:] = 1.0
    return m


def frame_mask(mode: str, source, cond, t_e):
    """T x H x W bool VACE mask: whole frames >= t_e ('full') or the dynamic zone ('zone', src/zone.py)."""
    if mode == "zone":
        from zone import zone_mask
        return zone_mask(source, cond, t_e)
    m = np.zeros(cond.shape[:3], bool)
    m[t_e:] = True
    return m


@torch.no_grad()
def encode(pipe, cond, target, t_e, device, dtype, mask_np=None):
    cv = to_video_tensor(cond, device, dtype)
    tv = to_video_tensor(target, device, dtype)
    if mask_np is None:
        m = mask_tensor(t_e, cv.shape, device, dtype)
    else:
        m = torch.from_numpy(mask_np).to(device=device, dtype=dtype)[None, None]
    ctx = pipe.prepare_video_latents(cv, m, [[]], None, device)
    ctx = torch.cat([ctx, pipe.prepare_masks(m, [[]], None)], dim=1).to(dtype)
    # Target latents with the pipeline's normalisation. (prepare_video_latents(mask=None) is broken in
    # diffusers 0.35.2: it calls .float() on the tuple returned by unbind.)
    vae = pipe.vae
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    x0 = vae.encode(tv.to(vae.dtype)).latent_dist.mode()
    x0 = (x0.float() - mean) * inv_std
    return ctx, x0


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float(10 * math.log10(255.0 ** 2 / max(mse, 1e-8)))



class Prefetcher:
    """Loads training pairs in background threads (np.load + zlib release the GIL), so decompressing the next
    samples overlaps with the GPU step. Draws pools by weight and retries pairs that fail to load (being written)."""

    def __init__(self, pools, weights, depth=8, workers=4, refine=False, ring=False, grey=False):
        from concurrent.futures import ThreadPoolExecutor
        self.pools, self.weights, self.refine, self.ring, self.grey = pools, weights, refine, ring, grey
        self.ex = ThreadPoolExecutor(max_workers=workers)
        self.q = [self.ex.submit(self._draw) for _ in range(depth)]

    def _draw(self):
        for _try in range(10):  # a pair being written right now fails to load: draw another
            pool = random.choices(self.pools, weights=self.weights)[0]
            try:
                path = random.choice(pool)
                if self.refine:  # round 17: degraded rough composite of the counterfactual as the input
                    d = np.load(path)
                    if "src_seg" in d.files:
                        from rough_composite import rough_composite
                        t_e = int(d["t_e"])
                        comp, m = rough_composite(d["source"], d["cond"], d["src_seg"], d["tgt_seg"], t_e,
                                                  rng=np.random.default_rng(random.getrandbits(32)), degrade=True,
                                                  ring=self.ring, grey_holes=self.grey)
                        return comp, d["target"], d["source"], t_e, m
                cond, target, source, t_e, _ = load_pair(path)
                return cond, target, source, t_e, None
            except Exception:  # noqa: BLE001
                continue
        raise RuntimeError("no loadable training pair in 10 draws")

    def next(self):
        fut = self.q.pop(0)
        self.q.append(self.ex.submit(self._draw))
        return fut.result()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--mix", type=float, nargs="*", default=None,
                    help="sampling weight per --train-dir (default: proportional to file count)")
    ap.add_argument("--val-dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--val-samples", type=int, default=4)
    ap.add_argument("--val-steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask-mode", choices=("full", "zone"), default="full")
    ap.add_argument("--future-dropout", type=float, default=0.0, help="round 7: P(grey the source future inside the zone)")
    ap.add_argument("--change-weight", type=float, default=1.0,
                    help="round 20: loss weight on latent cells where the target differs from cond (the consequence), 1 elsewhere")
    ap.add_argument("--keep-insert", action="store_true",
                    help="round 20: with --future-dropout, keep the inserted object's pixels (where cond differs from the source)")
    ap.add_argument("--grey-holes", action="store_true", help="round 17 r3: with --refine, grey the vacated positions")
    ap.add_argument("--ring", action="store_true", help="round 17 r2: with --refine, keep pasted sprite interiors out of the mask")
    ap.add_argument("--refine", action="store_true", help="round 17: train a refiner on rough composites (needs src_seg)")
    ap.add_argument("--dpo", type=float, default=0.0, help="round 7: Diffusion-DPO beta (target > no-consequence copy)")
    ap.add_argument("--accum", type=int, default=1, help="round 8: samples accumulated per rank per optimiser step")
    a = ap.parse_args()
    import os
    import torch.distributed as dist
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if world > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    main_rank = rank == 0
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); random.seed(a.seed + 1000 * rank)  # same LoRA init on every rank, different data
    device, dtype = f"cuda:{torch.cuda.current_device()}", torch.bfloat16

    pipe = WanVACEPipeline.from_pretrained(a.model, torch_dtype=dtype).to(device)
    with torch.no_grad():
        prompt_embeds, negative_embeds = pipe.encode_prompt(PROMPT, negative_prompt="", do_classifier_free_guidance=True,
                                                            device=device)
    pipe.text_encoder.to("cpu"); torch.cuda.empty_cache()

    tr = pipe.transformer
    tr.requires_grad_(False); pipe.vae.requires_grad_(False)
    tr.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights=True,
                              target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    tr.enable_gradient_checkpointing()
    params = [p for p in tr.parameters() if p.requires_grad]
    if main_rank:
        print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M, world {world}, accum {a.accum}, "
              f"effective batch {world * a.accum}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    n_vace = len(tr.config.vace_layers)
    scale = torch.ones(n_vace, device=device, dtype=dtype)

    pools = [sorted(d.glob("pair_*.npz")) for d in a.train_dir]
    weights = a.mix if a.mix else [len(p) for p in pools]
    assert len(weights) == len(pools) and all(len(p) for p in pools)
    print("train pools:", {str(d.name): (len(p), w) for d, p, w in zip(a.train_dir, pools, weights)}, flush=True)
    log = open(a.out / "train_log.jsonl", "a") if main_rank else open(os.devnull, "w")
    start = 1
    done_ckpts = sorted(a.out.glob("lora_step*"), key=lambda p: int(p.name[9:]))
    if done_ckpts:  # resume after a pre-emption / requeue (optimiser state is not restored)
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file
        sd = load_file(str(done_ckpts[-1] / "pytorch_lora_weights.safetensors"))
        sd = {k.removeprefix("transformer."): v for k, v in sd.items()}
        set_peft_model_state_dict(tr, sd)
        start = int(done_ckpts[-1].name[9:]) + 1
        if main_rank:
            print(f"resumed from {done_ckpts[-1].name}", flush=True)
    tr.train()
    prefetch = Prefetcher(pools, weights, refine=a.refine, ring=a.ring, grey=a.grey_holes)
    t0 = time.time()
    for step in range(start, a.steps + 1):
      opt.zero_grad(set_to_none=True)
      if step % 500 == 0:  # round 8: training may start while the data generator is still writing pairs
          pools = [sorted(d.glob("pair_*.npz")) for d in a.train_dir]
          prefetch.pools = pools
      for _micro in range(a.accum):
        cond, target, source, t_e, rmask = prefetch.next()
        fm = rmask if rmask is not None else frame_mask(a.mask_mode, source, cond, t_e)
        cin = cond
        if a.future_dropout > 0 and random.random() < a.future_dropout:
            hide = fm.copy(); hide[: min(t_e + 2, len(fm))] = False
            if a.keep_insert:  # round 20: grey only the source future, not the inserted object (round 14 F greyed both)
                hide &= np.abs(cond.astype(np.int16) - source.astype(np.int16)).max(-1) <= 20
            cin = cond.copy(); cin[hide] = 127
        ctx, x0 = encode(pipe, cin, target, t_e, device, dtype, fm)
        u = torch.rand(1, device=device)
        sigma = a.shift * u / (1 + (a.shift - 1) * u)
        eps = torch.randn_like(x0)
        xt = ((1 - sigma) * x0 + sigma * eps).to(dtype)
        with torch.autocast("cuda", dtype=dtype):
            pred = tr(hidden_states=xt, timestep=sigma * 1000, encoder_hidden_states=prompt_embeds,
                      control_hidden_states=ctx, control_hidden_states_scale=scale, return_dict=False)[0]
        if a.change_weight != 1.0:  # round 20: the consequence covers few pixels; copying is otherwise the cheap optimum
            import cv2 as _cv2
            chg = np.abs(target.astype(np.int16) - cond.astype(np.int16)).max(-1) > 25
            chg[:t_e] = False
            if chg.any():
                chg = np.stack([_cv2.dilate(c.astype(np.uint8), np.ones((9, 9), np.uint8)) for c in chg]).astype(bool)
                wl = 1.0 + (a.change_weight - 1.0) * _zone_latents(chg, x0.shape, device).float()
                loss = ((pred.float() - (eps - x0).float()) ** 2 * wl[None, None]).sum() / (wl.sum() * x0.shape[1])
            else:
                loss = F.mse_loss(pred.float(), (eps - x0).float())
        else:
            loss = F.mse_loss(pred.float(), (eps - x0).float())
        if a.dpo > 0:
            with torch.no_grad():
                xc = _latent(pipe, cond, device, dtype)  # rejected: nothing reacts (the paste video)
                zm = _zone_latents(fm, x0.shape, device)
            xtc = ((1 - sigma) * xc + sigma * eps).to(dtype)
            with torch.autocast("cuda", dtype=dtype):
                pred_c = tr(hidden_states=xtc, timestep=sigma * 1000, encoder_hidden_states=prompt_embeds,
                            control_hidden_states=ctx, control_hidden_states_scale=scale, return_dict=False)[0]
            err = lambda p, x: ((p.float() - (eps - x).float()) ** 2).mean(1)[0][zm].mean()
            l_t, l_c = err(pred, x0), err(pred_c, xc)
            with torch.no_grad():
                tr.disable_adapters()
                with torch.autocast("cuda", dtype=dtype):
                    r_t = tr(hidden_states=xt, timestep=sigma * 1000, encoder_hidden_states=prompt_embeds,
                             control_hidden_states=ctx, control_hidden_states_scale=scale, return_dict=False)[0]
                    r_c = tr(hidden_states=xtc, timestep=sigma * 1000, encoder_hidden_states=prompt_embeds,
                             control_hidden_states=ctx, control_hidden_states_scale=scale, return_dict=False)[0]
                tr.enable_adapters()
                lr_t, lr_c = err(r_t, x0), err(r_c, xc)
            dpo = -F.logsigmoid(-a.dpo * ((l_t - lr_t) - (l_c - lr_c)))
            loss = loss + dpo
        (loss / a.accum).backward()
      if world > 1:
        for p in params:
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
      torch.nn.utils.clip_grad_norm_(params, 1.0)
      opt.step()
      if step % 10 == 0:
          rec = {"step": step, "loss": round(loss.item(), 5), "sigma": round(sigma.item(), 3),
                 "sec": round(time.time() - t0, 1)}
          if a.dpo > 0:
              rec["dpo_margin"] = round(float(-((l_t - lr_t) - (l_c - lr_c))), 6)  # > 0: target improved more than the copy
          log.write(json.dumps(rec) + "\n"); log.flush()
          if step % 50 == 0 and main_rank:
              print(rec, flush=True)
      if (step % a.save_every == 0 or step == a.steps) and main_rank:
          pipe.save_lora_weights(a.out / f"lora_step{step}", transformer_lora_layers=_lora_state(tr))

    # ---------------- validation generation ----------------
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if not main_rank:
        return
    tr.eval()
    pipe.text_encoder.to(device)  # WanVACEPipeline.__call__ only accepts a string prompt, not embeddings alone
    results = []
    for vdir in a.val_dirs:
        for f in sorted(vdir.glob("pair_*.npz"))[: a.val_samples]:
            cond, target, source, t_e, meta = load_pair(f)
            h, w = cond.shape[1:3]
            video = [Image.fromarray(fr) for fr in cond]
            fm = frame_mask(a.mask_mode, source, cond, t_e)
            mask = [Image.fromarray(fm[t].astype(np.uint8) * 255) for t in range(len(cond))]
            gen = pipe(video=video, mask=mask, prompt=PROMPT, negative_prompt="",
                       height=h, width=w, num_frames=len(cond), num_inference_steps=a.val_steps, guidance_scale=5.0,
                       generator=torch.Generator(device).manual_seed(0), output_type="np").frames[0]
            gen_u8 = (np.clip(gen, 0, 1) * 255).round().astype(np.uint8)
            out_mp4 = a.out / "val" / vdir.name / f"{f.stem}.mp4"
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            export_to_video(list(np.clip(gen, 0, 1)), str(out_mp4), fps=12)  # expects floats in [0, 1]
            row = {"split": vdir.name, "pair": f.stem, "kind": meta["kind"], "t_e": t_e,
                   "psnr_gen_target_after": psnr(gen_u8[t_e:], target[t_e:]),
                   "psnr_cond_target_after": psnr(cond[t_e:], target[t_e:]),
                   "psnr_gen_source_after": psnr(gen_u8[t_e:], source[t_e:])}
            results.append(row)
            print(row, flush=True)
    (a.out / "val_results.json").write_text(json.dumps(results, indent=1))


@torch.no_grad()
def _latent(pipe, video, device, dtype):
    vae = pipe.vae
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    x = vae.encode(to_video_tensor(video, device, dtype).to(vae.dtype)).latent_dist.mode()
    return (x.float() - mean) * inv_std


def _zone_latents(fm, shape, device):
    """Pixel zone mask (T,H,W) -> latent cells (lt,lh,lw) as in scripts/diag_e2e.py; all latents if the zone is empty."""
    import cv2
    _, _, lt, lh, lw = shape
    T = fm.shape[0]
    out = np.zeros((lt, lh, lw), bool)
    for k in range(lt):
        fr = [0] if k == 0 else list(range(4 * k - 3, min(4 * k + 1, T)))
        out[k] = cv2.resize(fm[fr].any(0).astype(np.uint8), (lw, lh), interpolation=cv2.INTER_AREA) > 0
    if not out.any():
        out[:] = True
    return torch.from_numpy(out).to(device)


def _lora_state(model):
    from peft.utils import get_peft_model_state_dict
    return get_peft_model_state_dict(model)


if __name__ == "__main__":
    main()
