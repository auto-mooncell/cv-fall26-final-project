"""Round 29 arm K (venv sgr_vdn_h3): the round-28 f3 feeding (12 pinned in-video frames) PLUS H3's official I2VA
conditioning of frame 0 -- a separate keyframe block between text and audio held at t = 0.999 (render.py / the diffusers
fl2va blocks), the image shown to the Qwen3-VL text encoder as <Picture 1>, and the prompt opening with the I2VA
instruction line (VDN encode_keyframes.py). One change against round 28 (same pins, prompt text, steps, shift).
  encode: runs/r29/inputs_kf/<pair>/first.png -> runs/r29/h3_kf/prompts_kf/<pair>.pt (vendor encode_keyframes.py)
  run:    runs/r29/h3_kf/<pair>__kf_s<seed>.npz (gen 96 x 360 x 640 x 3)
Usage: r29_kf.py encode | r29_kf.py run --seed S"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/path/to/project/scripts")
import r24_h3 as RH  # noqa: E402
import r24_prompts as RP  # noqa: E402
import r25_h3real19 as R25  # noqa: E402

H = RH.H
ROOT = Path("/path/to/project")
INP = ROOT / "runs/r29/inputs_kf"
OUT = ROOT / "runs/r29/h3_kf"
VENDOR = Path("/path/to/visual-skill-lab/vendor/VDN-Minimax-H3")
I2VA = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."


def encode():
    (OUT / "prompts_kf").mkdir(parents=True, exist_ok=True)
    for d in sorted(INP.iterdir()):
        dst = OUT / "prompts_kf" / f"{d.name}.pt"
        if dst.exists():
            continue
        prompt = I2VA + "\n" + (d / "prompt.txt").read_text().strip() + RP.TAIL
        subprocess.run([sys.executable, "src/inference/encode_keyframes.py", "--prompt", prompt, "--first", str(d / "first.png"),
                        "--out", str(dst), "--model_root", str(H.UP), "--vae_root", str(H.UP)], cwd=VENDOR, check=True)
        pr = torch.load(dst, map_location="cpu", weights_only=False)
        print(d.name, "height x width", pr["height"], pr["width"], "cond", [tuple(c.shape) for c in pr["condition_latents"]], flush=True)


@torch.no_grad()
def run_kf(tr, vae, emb, tags, cond_lat0, cond, n_pin_frames, steps, seed, dev, video_shift=12.0, audio_shift=3.0, anchors=("first",)):
    """RH.run with one keyframe block ("first") in front of the video rows, as render.py lays it out."""
    T = len(cond)
    n_pix = RH.align_num_frames(T, 17, 5)
    idx = np.concatenate([np.arange(T), np.full(n_pix - T, T - 1)])
    L = RH.video_latent_num_frames(n_pix, 17, 5)
    groups = H.latent_frames_of(n_pix)
    pin_lat = torch.tensor([max(g) < n_pin_frames for g in groups])
    gen_tok = (~pin_lat)[:, None].expand(L, H.FH * H.FW).reshape(-1)
    cond_lat = RH.encode_vae_condition(vae, RH.canvas(cond[idx]).to(dev), H.PIXEL_MEAN, H.PIXEL_STD).to(dev)
    n_audio = RH.audio_latent_num_frames(n_pix)
    layout = RH.MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        tags, L, H.LH, H.LW, n_audio, H.PATCH, RH.AUDIO_CHANNELS, RH.AUDIO_TAG, RH.VIDEO_TAG, keyframe_anchors=tuple(anchors))
    pos, ttags, vid_idx, aud_idx, txt_idx, n_c, _ = layout
    pos, ttags, vid_idx, aud_idx, txt_idx = (x.to(dev) for x in (pos, ttags, vid_idx, aud_idx, txt_idx))
    sch, asch = RH.MiniMaxH3Scheduler(shift=video_shift), RH.MiniMaxH3Scheduler(shift=audio_shift)
    sch.set_timesteps(steps + 1, device=dev)
    asch.set_timesteps(steps + 1, device=dev)
    g = torch.Generator(dev).manual_seed(seed)
    kf = cond_lat0.to(dev, torch.float32)
    kf_rows = RH.patchify_video_latents(sch.scale_noise(kf, H.PIN_T, torch.randn(kf.shape, generator=g, device=dev)), H.PATCH)
    assert kf_rows.shape[0] == n_c, (kf_rows.shape, n_c)
    pinned = RH.patchify_video_latents(sch.scale_noise(cond_lat, H.PIN_T, torch.randn(cond_lat.shape, generator=g, device=dev)), H.PATCH)
    rows = RH.patchify_video_latents(torch.randn((1, 24, L, H.LH, H.LW), generator=g, device=dev), H.PATCH)
    pin_v = ~gen_tok.to(dev)
    rows[pin_v] = pinned[pin_v]
    rows = torch.cat([kf_rows, rows])
    held = rows.clone()
    pin = torch.cat([torch.ones(n_c, dtype=torch.bool, device=dev), pin_v])
    assert rows.shape[0] == vid_idx.numel()
    audio = torch.randn((n_audio * RH.AUDIO_CHANNELS, 32), generator=g, device=dev)
    seq = pos.shape[0]
    for t, at in zip(sch.timesteps, asch.timesteps):
        rt = torch.full((seq,), float(t), dtype=torch.float32, device=dev)
        rt[vid_idx[pin]] = max(float(t), H.PIN_T)
        rt[aud_idx] = float(at)
        ts, ti = torch.unique(rt, sorted=True, return_inverse=True)
        v, a = tr(hidden_states=rows[None], audio_hidden_states=audio[None], encoder_hidden_states=emb[None],
                  timestep=ts, timestep_indices=ti, token_tags=ttags, position_ids=pos, video_indices=vid_idx,
                  audio_indices=aud_idx, text_indices=txt_idx, return_dict=False)
        rows = sch.step(v[0].float(), t, rows, return_dict=False)[0]
        rows[pin] = held[pin]
        audio = asch.step(a[0].float(), at, audio, return_dict=False)[0]
    rows = rows[n_c:]
    x = rows.reshape(1, L, H.FH, H.FW, 24, *H.PATCH).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, L, H.LH, H.LW)
    mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
    with torch.autocast("cuda", dtype=torch.float16):
        vid = vae.decode(x * std + mean, return_dict=False)[0]
    vid = vid.float() * torch.tensor(H.PIXEL_STD, device=dev).view(1, -1, 1, 1, 1) + torch.tensor(H.PIXEL_MEAN, device=dev).view(1, -1, 1, 1, 1)
    y = vid[0].permute(1, 0, 2, 3)[:T]
    y = RH.F.interpolate(y, size=(360, 640), mode="bilinear", align_corners=False, antialias=True)
    return (y.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def run(seed, steps=50):
    pairs = sorted(d.name for d in INP.iterdir() if not (OUT / f"{d.name}__kf_s{seed}.npz").exists())
    print("todo", len(pairs), flush=True)
    if not pairs:
        return
    dev = "cuda"
    tr = RH.MiniMaxH3Transformer3DModel.from_pretrained(H.BASE, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev).eval()
    vae = RH.AutoencoderKLMiniMaxH3.from_pretrained(H.UP, subfolder="vae").to(dev).eval()
    for p in pairs:
        dst = OUT / f"{p}__kf_s{seed}.npz"
        if dst.exists() or not RH.claim(dst):
            continue
        none = R25.read(INP / p / "none.mp4")
        t_e = json.load(open(INP / p / "meta.json"))["t_e"]
        T = len(none)
        pr = torch.load(OUT / "prompts_kf" / f"{p}.pt", map_location="cpu", weights_only=False)
        emb, tags = pr["prompt_embeds"].to(dev, torch.bfloat16), pr["text_token_tags"]
        groups = H.latent_frames_of(RH.align_num_frames(T, 17, 5))
        hold = max(next(gr for gr in groups if t_e in gr)) + 1
        cond = np.concatenate([none[:hold], np.repeat(none[hold - 1:hold], T - hold, 0)])
        t0 = time.time()
        out = run_kf(tr, vae, emb, tags, pr["condition_latents"][0], cond, hold, steps, seed, dev)
        np.savez_compressed(str(dst)[:-4] + ".tmp.npz", gen=out, t_e=t_e, pinned_frames=hold)
        Path(str(dst)[:-4] + ".tmp.npz").rename(dst)
        print(p, "kf", f"pinned {hold}", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    encode() if a.step == "encode" else run(a.seed)
