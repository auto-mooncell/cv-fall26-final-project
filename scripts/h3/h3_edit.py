"""Round 20 E8 (MiniMax H3 backbone): zone-masked editing with H3's per-row timesteps, zero-shot or with a LoRA.

H3 (33B, guidance-distilled t2va / fl2va) has no VACE mask input, but every packed row carries its own timestep and
fl2va pins its keyframe rows at t = 0.999 (just short of clean). Here the rows of the generated video itself are pinned
the same way wherever the zone (src/zone.py, precomputed by h3_prep_zone.py) is off: they hold the cond video's latents
(the intervention pasted, the source elsewhere), and only zone rows are denoised. Frames before t_e are outside the zone,
so the model sees the source past and the pasted object, and regenerates the zone after t_e.
Clips are 49 frames at 12 fps (480x272); each frame is shown twice (24 fps, H3's rate), padded to 17 n + 5 frames,
resized to H3's 768 x 1344 canvas (16x VAE, 2x2 patch = 32 px tokens). Output: every second frame, back at 480x272,
hard-composited with cond outside the zone, saved as DIR/{stem}_s{seed}.npz (key gen) for eval_heldout_pairs.py npz:DIR.
Usage (venv sgr_vdn_h3): h3_edit.py OUTDIR PAIR.npz [...] [--steps 50 --seed 42 --lora DIR --prompt runs/h3/prompt.pt]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

VDN = Path("/path/to/visual-skill-lab/vendor/VDN-Minimax-H3")
sys.path.insert(0, str(VDN))
from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.before_denoise import (  # noqa: E402
    MiniMaxH3PrepareLayoutStep, patchify_video_latents)
from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (  # noqa: E402
    MINIMAX_H3_AUDIO_CHANNELS as AUDIO_CHANNELS, MINIMAX_H3_AUDIO_TAG as AUDIO_TAG,
    MINIMAX_H3_VIDEO_TAG as VIDEO_TAG, align_num_frames, audio_latent_num_frames, video_latent_num_frames)

R = Path("/path/to/project")
HF = Path("/path/to/visual-skill-lab/.hf_home/hub")
BASE = HF / "models--OpenVDN--vdn-minimax-h3/snapshots/2ce18deb1d1c6b115d6bb3732f3750fdbac95173/h3-base"
UP = HF / "models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe"
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PIN_T = 0.999
CH, CW = 768, 1344
LH, LW = CH // 16, CW // 16          # latent grid 48 x 84
PATCH = (1, 2, 2)
FH, FW = LH // 2, LW // 2            # token grid 24 x 42


def latent_frames_of(n_pix):
    """Pixel frames covered by each latent frame for 17 n + 5 frames -> 5 n + 2 latents: the first 5 frames give 2
    latents (frame 0 alone, then 1-4), every further 17 frames give 5 (proportional split)."""
    groups = [[0], [1, 2, 3, 4]]
    for c in range((n_pix - 5) // 17):
        s = 5 + 17 * c
        b = np.linspace(s, s + 17, 6).round().astype(int)
        groups += [list(range(b[k], b[k + 1])) for k in range(5)]
    return groups


def to_canvas(v):
    """T x 272 x 480 x 3 uint8 -> 1 x 3 x T x 768 x 1344 uint8 (bicubic)."""
    x = torch.from_numpy(v).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(CH, CW), mode="bicubic", align_corners=False).clamp(0, 255).round()
    return x.permute(1, 0, 2, 3)[None].to(torch.uint8)


def from_canvas(v):
    """1 x 3 x T x 768 x 1344 float in [0, 1] -> T x 272 x 480 x 3 uint8."""
    x = v[0].permute(1, 0, 2, 3).float()
    x = F.interpolate(x, size=(272, 480), mode="bilinear", align_corners=False, antialias=True)
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def edit(tr, vae, prompt_embeds, text_tags, cond, zone, steps, seed, dev, video_shift=12.0, audio_shift=3.0):
    T = len(cond)
    idx = np.repeat(np.arange(T), 2)                       # 12 -> 24 fps
    n_pix = align_num_frames(len(idx), 17, 5)
    idx = np.concatenate([idx, np.full(n_pix - len(idx), T - 1)])
    L = video_latent_num_frames(n_pix, 17, 5)
    groups = latent_frames_of(n_pix)
    assert len(groups) == L, (len(groups), L)
    # token-level generate mask: a token is generated if the zone touches its 32 px cell in any covered frame
    z = torch.from_numpy(zone[idx].astype(np.float32))[:, None]
    z = F.adaptive_max_pool2d(F.interpolate(z, size=(CH, CW), mode="nearest"), (FH, FW))[:, 0] > 0
    gen_tok = torch.stack([z[g].any(0) for g in groups]).reshape(-1)          # L*FH*FW, t-major
    cond_lat = encode_vae_condition(vae, to_canvas(cond[idx]).to(dev), PIXEL_MEAN, PIXEL_STD).to(dev)
    n_audio = audio_latent_num_frames(n_pix)
    layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        text_tags, L, LH, LW, n_audio, PATCH, AUDIO_CHANNELS, AUDIO_TAG, VIDEO_TAG, keyframe_anchors=())
    pos, tags, vid_idx, aud_idx, txt_idx, n_cond_rows, _ = layout
    pos, tags, vid_idx, aud_idx, txt_idx = (x.to(dev) for x in (pos, tags, vid_idx, aud_idx, txt_idx))
    sch, asch = MiniMaxH3Scheduler(shift=video_shift), MiniMaxH3Scheduler(shift=audio_shift)
    sch.set_timesteps(steps + 1, device=dev)
    asch.set_timesteps(steps + 1, device=dev)
    g = torch.Generator(dev).manual_seed(seed)
    cond_rows = patchify_video_latents(cond_lat, PATCH)
    pin = ~gen_tok.to(dev)
    pinned = patchify_video_latents(sch.scale_noise(cond_lat, PIN_T, torch.randn(cond_lat.shape, generator=g, device=dev)), PATCH)
    rows = patchify_video_latents(torch.randn((1, 24, L, LH, LW), generator=g, device=dev), PATCH)
    rows[pin] = pinned[pin]
    audio = torch.randn((n_audio * AUDIO_CHANNELS, 32), generator=g, device=dev)
    seq = pos.shape[0]
    for t, at in zip(sch.timesteps, asch.timesteps):
        rt = torch.full((seq,), float(t), dtype=torch.float32, device=dev)
        rt[vid_idx[pin]] = max(float(t), PIN_T)
        rt[aud_idx] = float(at)
        ts, ti = torch.unique(rt, sorted=True, return_inverse=True)
        v, a = tr(hidden_states=rows[None], audio_hidden_states=audio[None], encoder_hidden_states=prompt_embeds[None],
                  timestep=ts, timestep_indices=ti, token_tags=tags, position_ids=pos, video_indices=vid_idx,
                  audio_indices=aud_idx, text_indices=txt_idx, return_dict=False)
        rows = sch.step(v[0].float(), t, rows, return_dict=False)[0]
        rows[pin] = pinned[pin]
        audio = asch.step(a[0].float(), at, audio, return_dict=False)[0]
    x = rows.reshape(1, L, FH, FW, 24, *PATCH).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, L, LH, LW)
    mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
    with torch.autocast("cuda", dtype=torch.float16):
        vid = vae.decode(x * std + mean, return_dict=False)[0]
    vid = vid.float() * torch.tensor(PIXEL_STD, device=dev).view(1, -1, 1, 1, 1) + torch.tensor(PIXEL_MEAN, device=dev).view(1, -1, 1, 1, 1)
    out = from_canvas(vid)[0:2 * T:2]
    return np.where(zone[..., None], out, cond), float(gen_tok.float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("pairs", nargs="+", type=Path)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--prompt", type=Path, default=R / "runs/h3/prompt_physics.pt")
    ap.add_argument("--zones", type=Path, default=R / "runs/h3/zones")
    a = ap.parse_args()
    dev = "cuda"
    tr = MiniMaxH3Transformer3DModel.from_pretrained(BASE, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev).eval()
    if a.lora:
        from peft import PeftModel
        tr = PeftModel.from_pretrained(tr, a.lora).merge_and_unload().eval()
    vae = AutoencoderKLMiniMaxH3.from_pretrained(UP, subfolder="vae").to(dev).eval()
    p = torch.load(a.prompt, map_location="cpu", weights_only=True)
    emb, tags = p["prompt_embeds"].to(dev, torch.bfloat16), p["text_token_tags"]
    a.out.mkdir(parents=True, exist_ok=True)
    for f in a.pairs:
        o = a.out / f"{f.stem}_s{a.seed}.npz"
        if o.exists():
            continue
        d = np.load(f)
        zone = np.unpackbits(np.load(a.zones / f"{f.stem}.npz")["zone"])[: d["cond"].size // 3].reshape(d["cond"].shape[:3]).astype(bool)
        t0 = time.time()
        g, frac = edit(tr, vae, emb, tags, d["cond"], zone, a.steps, a.seed, dev)
        np.savez_compressed(o, gen=g)
        print(f.stem, f"gen tokens {frac:.2f}", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()


VDN8 = BASE.parent / "stage-dmd-step-250"
VDN8_LOCAL = Path("/path/to/project/cache/vdn8")


def load_vdn8(dev):
    """The 8-step DMD-distilled VDN-H3 transformer (stage-dmd-step-250): the base above with the VDN hybrid attention
    transform, its linear branch and its LoRA adapters folded in, built by the checkpoint's own diffusers module. Same
    forward signature as MiniMaxH3Transformer3DModel, so r24_h3.run and the pinning loops take it unchanged. Its config
    (configs/inference/8nfe.yaml in the vendor repo) samples 8 steps with video_shift 12, audio_shift 3. Needs
    HF_HOME=/path/to/visual-skill-lab/.hf_home (the base is resolved by repo id, offline)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("modeling_vdn_h3", VDN8 / "diffusers/modeling_vdn_h3.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["modeling_vdn_h3"] = m  # torch.compile resolves its functions by module name
    spec.loader.exec_module(m)
    # Local mirror (cache/vdn8): the published config names the base by repo id, which the offline hub cannot resolve;
    # the mirror config points it at the snapshot directory, and adapters / linear_branch are symlinks into it.
    return m.VDNMiniMaxH3Transformer3DModel.from_pretrained(
        str(VDN8_LOCAL), subfolder="stage-dmd-step-250/diffusers", torch_dtype=torch.bfloat16).to(dev).eval()
