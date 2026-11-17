"""Round 24: MiniMax-H3 (33B, zero-shot) continues real clips after an edited frame t. Full-frame generation after the
pinned rows (no zone), per-latent-row pinning as in scripts/h3/h3_edit.py (pinned rows held at t = 0.999).
Arms (same prompt, seed, steps):
  hist  pinned: the real 24 fps prefix [0, t) + the edited frame t, held to the end of its latent group; generated: rest.
  frame pinned: only the edited frame (as frame 0 of a clip of length T - t); output = real prefix + generated (splice).
  null  as hist with the UNEDITED frame t (does H3 reproduce the filmed future?), once per clip.
Inputs: runs/r24/src24/{clip}.npy (r24_edit.py), runs/r24/edits/{id}.png, runs/r24/prompts/{key}.pt (r24_prompts.py).
Out: runs/r24/gen/{key}__{arm}_s{seed}.npz (gen: T x 360 x 640 x 3 uint8, t24, pinned_frames). Skips existing outputs.
Usage (venv sgr_vdn_h3): r24_h3.py [--shard i/n] [--seed 42] [--steps 50] [--only key,key]"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, "/path/to/project/scripts/h3")
import h3_edit as H  # noqa: E402  (also puts the patched VDN diffusers on sys.path)
from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep, patchify_video_latents  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (  # noqa: E402
    MINIMAX_H3_AUDIO_CHANNELS as AUDIO_CHANNELS, MINIMAX_H3_AUDIO_TAG as AUDIO_TAG,
    MINIMAX_H3_VIDEO_TAG as VIDEO_TAG, align_num_frames, audio_latent_num_frames, video_latent_num_frames)

R = Path("/path/to/project/runs/r24")


def canvas(v):
    """T x 720 x 1280 x 3 uint8 -> 1 x 3 x T x 768 x 1344 uint8."""
    x = torch.from_numpy(v).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(H.CH, H.CW), mode="bicubic", align_corners=False).clamp(0, 255).round()
    return x.permute(1, 0, 2, 3)[None].to(torch.uint8)


SKIP_HOLD = os.environ.get("H3_SKIPHOLD") == "1"  # opt-in until checked against the full loop

@torch.no_grad()
def run(tr, vae, emb, tags, cond, n_pin_frames, steps, seed, dev, video_shift=12.0, audio_shift=3.0,
        inject=None, inject_sigma=None, zone=None, clock=None, free=None, free_src=None, free_sigma=None,
        obj=None):
    """cond: T x 720 x 1280 x 3. Latent rows whose pixel frames all lie in [0, n_pin_frames) are pinned to cond.
    inject (round 55b, soft source injection): T frames of the SOURCE video. Every unpinned row starts from the
    source latents noised to inject_sigma (t = 1 - sigma) instead of pure noise, and is held there (timestep
    1 - sigma, no update) during the schedule steps that are noisier than that; audio runs its full schedule.
    zone (round 58b, region pinning as in h3_edit.edit): T x h x w bool, True = generate. Tokens of unpinned rows whose
    32 px cell the zone touches in none of the row's frames are pinned to cond too, so cond must then be the full video
    (not a frozen tail): H3 sees the cond video losslessly outside the zone and generates only inside it.
    clock (round 58d, soft dual clock after Time-to-Move; needs zone): instead of pinning the tokens outside the zone,
    they are reset to cond noised to the CURRENT t (t * cond + (1 - t) * their own start noise) at every step whose
    sigma = 1 - t exceeds clock, and run free below it; tokens inside the zone run free throughout. The outside thus
    follows cond for the coarse steps and is regenerated only in the last fine steps, so it can adapt to the edit.
    free (round 105, ): T x h x w bool inside the zone; tokens it touches get
    NO injected pixels: they start from pure noise and are denoised over the full schedule, so areas the harness
    erased or filled are drawn by H3 from the surrounding scene instead of copied from a hand-made composite.
    free_src / free_sigma (round 99h): free tokens start from free_src (e.g. the source video) noised to free_sigma
    instead of pure noise and wait there like injected rows: a weak layout hint (round 99g: large pure-noise areas
    invented people and motion)."""
    T = len(cond)
    n_pix = align_num_frames(T, 17, 5)
    idx = np.concatenate([np.arange(T), np.full(n_pix - T, T - 1)])
    L = video_latent_num_frames(n_pix, 17, 5)
    groups = H.latent_frames_of(n_pix)
    assert len(groups) == L
    pin_lat = torch.tensor([max(g) < n_pin_frames for g in groups])
    gen_tok = (~pin_lat)[:, None].expand(L, H.FH * H.FW).reshape(-1)
    if zone is not None:
        z = torch.from_numpy(np.asarray(zone)[idx].astype(np.float32))[:, None]
        z = F.adaptive_max_pool2d(F.interpolate(z, size=(H.CH, H.CW), mode="nearest"), (H.FH, H.FW))[:, 0] > 0
        inside = torch.stack([z[gr].any(0) for gr in groups]).reshape(-1)
    free_tok = None
    if free is not None and zone is not None:
        fz = torch.from_numpy(np.asarray(free)[idx].astype(np.float32))[:, None]
        fz = F.adaptive_max_pool2d(F.interpolate(fz, size=(H.CH, H.CW), mode="nearest"), (H.FH, H.FW))[:, 0] > 0
        free_tok = torch.stack([fz[gr].any(0) for gr in groups]).reshape(-1)
        if obj is not None:  # round 108: a token showing a body in any frame of its group is never free
            oz = torch.from_numpy(np.asarray(obj)[idx].astype(np.float32))[:, None]
            oz = F.adaptive_max_pool2d(F.interpolate(oz, size=(H.CH, H.CW), mode="nearest"), (H.FH, H.FW))[:, 0] > 0
            obj_tok = torch.stack([oz[gr].any(0) for gr in groups]).reshape(-1)
            print("  round 108: free tokens", int(free_tok.sum()), "of which show a body", int((free_tok & obj_tok).sum()), flush=True)
            free_tok = free_tok & ~obj_tok
    if zone is not None:  # 11-17 fix: bcd631e had moved these two lines under 'if free', so --zone without --free pinned nothing
        anc = (gen_tok & ~inside) if clock is not None else None
        gen_tok = gen_tok if clock is not None else gen_tok & inside
    cond_lat = encode_vae_condition(vae, canvas(cond[idx]).to(dev), H.PIXEL_MEAN, H.PIXEL_STD).to(dev)
    n_audio = audio_latent_num_frames(n_pix)
    layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        tags, L, H.LH, H.LW, n_audio, H.PATCH, AUDIO_CHANNELS, AUDIO_TAG, VIDEO_TAG, keyframe_anchors=())
    pos, ttags, vid_idx, aud_idx, txt_idx, _, _ = layout
    pos, ttags, vid_idx, aud_idx, txt_idx = (x.to(dev) for x in (pos, ttags, vid_idx, aud_idx, txt_idx))
    sch, asch = MiniMaxH3Scheduler(shift=video_shift), MiniMaxH3Scheduler(shift=audio_shift)
    sch.set_timesteps(steps + 1, device=dev)
    asch.set_timesteps(steps + 1, device=dev)
    g = torch.Generator(dev).manual_seed(seed)
    pin = ~gen_tok.to(dev)
    if free_tok is not None:
        free_tok = free_tok.to(dev) & ~pin
    pinned = patchify_video_latents(sch.scale_noise(cond_lat, H.PIN_T, torch.randn(cond_lat.shape, generator=g, device=dev)), H.PATCH)
    rows = patchify_video_latents(torch.randn((1, 24, L, H.LH, H.LW), generator=g, device=dev), H.PATCH)
    rows[pin] = pinned[pin]
    noise0 = rows.clone()
    if clock is not None:
        anc = anc.to(dev)
        eps0, cpat = rows.clone(), patchify_video_latents(cond_lat, H.PATCH)
    t_inj = None
    t_free = None
    if inject is not None:
        # snap to the first schedule point at or below the requested noise, so the Euler step that resumes the
        # injected rows uses exactly their noise level
        t_inj = min(float(x) for x in sch.timesteps if float(x) >= 1.0 - float(inject_sigma))
        src_lat = encode_vae_condition(vae, canvas(inject[idx]).to(dev), H.PIXEL_MEAN, H.PIXEL_STD).to(dev)
        inj = patchify_video_latents(sch.scale_noise(src_lat, t_inj, torch.randn(src_lat.shape, generator=g, device=dev)), H.PATCH)
        rows[~pin] = inj[~pin]
        if free_tok is not None:
            rows[free_tok] = noise0[free_tok]
            if free_src is not None and free_sigma is not None:
                t_free = min(float(x) for x in sch.timesteps if float(x) >= 1.0 - float(free_sigma))
                f_lat = encode_vae_condition(vae, canvas(free_src[idx]).to(dev), H.PIXEL_MEAN, H.PIXEL_STD).to(dev)
                inj2 = patchify_video_latents(sch.scale_noise(f_lat, t_free, torch.randn(f_lat.shape, generator=g, device=dev)), H.PATCH)
                rows[free_tok] = inj2[free_tok]
    audio = torch.randn((n_audio * AUDIO_CHANNELS, 32), generator=g, device=dev)
    seq = pos.shape[0]
    for t, at in zip(sch.timesteps, asch.timesteps):
        hold_v = t_inj is not None and float(t) < t_inj  # injected rows wait at their noise level
        if clock is not None and 1.0 - float(t) > clock:
            rows[anc] = (float(t) * cpat + (1.0 - float(t)) * eps0)[anc]
        if hold_v and SKIP_HOLD and free_tok is None:  # audit 7: while the injected rows wait, the 33B pass changes only the audio
            sch.step(torch.zeros_like(rows), t, rows, return_dict=False)  # schedule index advances, rows unchanged
            asch.step(torch.zeros_like(audio), at, audio, return_dict=False)
            continue
        rt = torch.full((seq,), t_inj if hold_v else float(t), dtype=torch.float32, device=dev)
        if free_tok is not None:
            hold_f = t_free is not None and float(t) < t_free
            rt[vid_idx[free_tok]] = t_free if hold_f else float(t)  # free rows: pure noise, or wait at free_sigma
        rt[vid_idx[pin]] = max(float(t), H.PIN_T)
        rt[aud_idx] = float(asch.timesteps[0]) if (SKIP_HOLD and t_inj is not None) else float(at)  # audio stays noise
        ts, ti = torch.unique(rt, sorted=True, return_inverse=True)
        v, a = tr(hidden_states=rows[None], audio_hidden_states=audio[None], encoder_hidden_states=emb[None],
                  timestep=ts, timestep_indices=ti, token_tags=ttags, position_ids=pos, video_indices=vid_idx,
                  audio_indices=aud_idx, text_indices=txt_idx, return_dict=False)
        nxt = sch.step(v[0].float(), t, rows, return_dict=False)[0]  # always stepped, so the schedule index advances
        keep_f = rows[free_tok].clone() if (free_tok is not None and t_free is not None and float(t) < t_free) else None
        if not hold_v:
            rows = nxt
        elif free_tok is not None:
            rows[free_tok] = nxt[free_tok]
        if keep_f is not None:
            rows[free_tok] = keep_f
        rows[pin] = pinned[pin]
        if not (SKIP_HOLD and t_inj is not None):
            audio = asch.step(a[0].float(), at, audio, return_dict=False)[0]
    x = rows.reshape(1, L, H.FH, H.FW, 24, *H.PATCH).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, L, H.LH, H.LW)
    mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
    with torch.autocast("cuda", dtype=torch.float16):
        vid = vae.decode(x * std + mean, return_dict=False)[0]
    vid = vid.float() * torch.tensor(H.PIXEL_STD, device=dev).view(1, -1, 1, 1, 1) + torch.tensor(H.PIXEL_MEAN, device=dev).view(1, -1, 1, 1, 1)
    y = vid[0].permute(1, 0, 2, 3)[:T]
    y = F.interpolate(y, size=(360, 640), mode="bilinear", align_corners=False, antialias=True)
    return (y.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def run_flowedit(tr, vae, emb, tags, cond_src, cond_tar, src, n_pin_frames, steps, seed, dev, sigma_max=0.9,
                 video_shift=12.0, fixed_noise=False):
    """Round 58c: FlowEdit (Kulikov et al., inversion-free editing for flow models) on H3. The edited latent z starts
    AT the source video's latents (all of it, so the source reaches every frame without compression) and moves only
    by the difference of two velocities: target pass (pinned rows = cond_tar's prefix, e.g. the edited frames) minus
    source pass (pinned rows = cond_src's prefix, the source frames), evaluated on coupled noisy points
    zs = noise(src, t), zt = z + zs - src, for the schedule steps with sigma <= sigma_max. H3's velocity is data-ward
    (x0 = x_t + sigma v) and its Euler step is linear in v, so z <- step(v_t - v_s, t, z) = z + (sigma - sigma_next)
    (v_t - v_s). Same text for both passes; audio held as noise (timestep of pure noise) and never stepped.
    fixed_noise (round 58d, IF-V2V arXiv 2509.21917 Alg. 1 with lambda 1): one noise draw for the whole run instead
    of a fresh one per step. Then zt is exactly IF-V2V's target trajectory (z_tar <- z_tar + d(v_tar + v_gt - v_src),
    v_gt = x_src - eps in H3's data-ward sign, z_src = noise(x_src, t, eps)); its flow-warped noise and beta-scaled
    source frames in the image condition are not used (H3 has no such condition; the source enters as x_src)."""
    T = len(cond_tar)
    n_pix = align_num_frames(T, 17, 5)
    idx = np.concatenate([np.arange(T), np.full(n_pix - T, T - 1)])
    L = video_latent_num_frames(n_pix, 17, 5)
    groups = H.latent_frames_of(n_pix)
    assert len(groups) == L
    pin_lat = torch.tensor([max(g) < n_pin_frames for g in groups])
    gen_tok = (~pin_lat)[:, None].expand(L, H.FH * H.FW).reshape(-1)

    def enc(v):
        return patchify_video_latents(encode_vae_condition(vae, canvas(v[idx]).to(dev), H.PIXEL_MEAN, H.PIXEL_STD).to(dev), H.PATCH)
    n_audio = audio_latent_num_frames(n_pix)
    layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        tags, L, H.LH, H.LW, n_audio, H.PATCH, AUDIO_CHANNELS, AUDIO_TAG, VIDEO_TAG, keyframe_anchors=())
    pos, ttags, vid_idx, aud_idx, txt_idx, _, _ = layout
    pos, ttags, vid_idx, aud_idx, txt_idx = (x.to(dev) for x in (pos, ttags, vid_idx, aud_idx, txt_idx))
    sch = MiniMaxH3Scheduler(shift=video_shift)
    sch.set_timesteps(steps + 1, device=dev)
    g = torch.Generator(dev).manual_seed(seed)
    pin = ~gen_tok.to(dev)
    x_src = enc(src)
    ps, pt = enc(cond_src), enc(cond_tar)
    ps = sch.scale_noise(ps, H.PIN_T, torch.randn(ps.shape, generator=g, device=dev))
    pt = sch.scale_noise(pt, H.PIN_T, torch.randn(pt.shape, generator=g, device=dev))
    audio = torch.randn((n_audio * AUDIO_CHANNELS, 32), generator=g, device=dev)
    seq = pos.shape[0]

    def vel(rows, t):
        rt = torch.full((seq,), float(t), dtype=torch.float32, device=dev)
        rt[vid_idx[pin]] = max(float(t), H.PIN_T)
        rt[aud_idx] = 0.0
        ts, ti = torch.unique(rt, sorted=True, return_inverse=True)
        v, _ = tr(hidden_states=rows[None], audio_hidden_states=audio[None], encoder_hidden_states=emb[None],
                  timestep=ts, timestep_indices=ti, token_tags=ttags, position_ids=pos, video_indices=vid_idx,
                  audio_indices=aud_idx, text_indices=txt_idx, return_dict=False)
        return v[0].float()
    z = x_src.clone()
    eps = torch.randn(z.shape, generator=g, device=dev) if fixed_noise else None
    for t in sch.timesteps:
        if 1.0 - float(t) > sigma_max:
            z = sch.step(torch.zeros_like(z), t, z, return_dict=False)[0]   # advances the schedule index; z unchanged
            continue
        zs = sch.scale_noise(x_src, t, eps if fixed_noise else torch.randn(z.shape, generator=g, device=dev))
        zt = z + zs - x_src
        zs[pin], zt[pin] = ps[pin], pt[pin]
        dv = vel(zt, t) - vel(zs, t)
        dv[pin] = 0
        z = sch.step(dv, t, z, return_dict=False)[0]
    z[pin] = pt[pin]
    x = z.reshape(1, L, H.FH, H.FW, 24, *H.PATCH).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, L, H.LH, H.LW)
    mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
    with torch.autocast("cuda", dtype=torch.float16):
        vid = vae.decode(x * std + mean, return_dict=False)[0]
    vid = vid.float() * torch.tensor(H.PIXEL_STD, device=dev).view(1, -1, 1, 1, 1) + torch.tensor(H.PIXEL_MEAN, device=dev).view(1, -1, 1, 1, 1)
    y = vid[0].permute(1, 0, 2, 3)[:T]
    y = F.interpolate(y, size=(360, 640), mode="bilinear", align_corners=False, antialias=True)
    return (y.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def claim(dst):
    """Several workers (one per allocation) share the item list; a claim older than 20 min belongs to a preempted run."""
    import os
    import time as _t
    c = str(dst) + ".claim"
    try:
        if _t.time() - os.path.getmtime(c) > 1200:
            os.remove(c)
    except OSError:
        pass
    try:
        os.close(os.open(c, os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def small(v):
    x = torch.from_numpy(v).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(360, 640), mode="bilinear", align_corners=False, antialias=True)
    return x.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()


def jobs(spec):
    out = []
    for it in spec["items"]:
        out += [(it["id"], it["clip"], it["t_e"], "hist"), (it["id"], it["clip"], it["t_e"], "frame")]
    seen = set()
    for it in spec["items"]:
        if it["clip"] not in seen:
            seen.add(it["clip"])
            out.append((f"null__{it['clip']}", it["clip"], it["t_e"], "null"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    spec = json.load(open(R / "items.json"))
    js = [j for k, j in enumerate(jobs(spec)) if k % n == i and (not a.only or j[0] in a.only.split(","))]
    (R / "gen").mkdir(parents=True, exist_ok=True)
    js = [j for j in js if not (R / "gen" / f"{j[0]}__{j[3]}_s{a.seed}.npz").exists()]
    print("todo", len(js), flush=True)
    if not js:
        return
    dev = "cuda"
    tr = MiniMaxH3Transformer3DModel.from_pretrained(H.BASE, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev).eval()
    vae = AutoencoderKLMiniMaxH3.from_pretrained(H.UP, subfolder="vae").to(dev).eval()
    for key, clip, t_e, arm in js:
        dst = R / "gen" / f"{key}__{arm}_s{a.seed}.npz"
        if dst.exists() or not claim(dst):
            continue
        src = np.load(R / "src24" / f"{clip}.npy")
        T = len(src)
        t = int(round(t_e * 24 / 30))
        p = torch.load(R / "prompts" / f"{key}.pt", map_location="cpu", weights_only=False)
        emb, tags = p["prompt_embeds"].to(dev, torch.bfloat16), p["text_token_tags"]
        fr = src[t] if arm == "null" else np.asarray(Image.open(R / "edits" / f"{key}.png").convert("RGB"))
        t0 = time.time()
        if arm == "frame":
            cond = np.repeat(fr[None], T - t, 0)
            g = run(tr, vae, emb, tags, cond, 1, a.steps, a.seed, dev)
            out, npin = np.concatenate([small(src[:t]), g]), t + 1
        else:
            groups = H.latent_frames_of(align_num_frames(T, 17, 5))
            hold = max(next(gr for gr in groups if t in gr)) + 1     # end of the latent group that contains t
            cond = np.concatenate([src[:t], np.repeat(fr[None], T - t, 0)])
            out, npin = run(tr, vae, emb, tags, cond, hold, a.steps, a.seed, dev), hold
        np.savez_compressed(str(dst)[:-4] + ".tmp.npz", gen=out, t24=t, pinned_frames=npin)
        Path(str(dst)[:-4] + ".tmp.npz").rename(dst)
        print(key, arm, f"T {T} t {t} pinned {npin}", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
