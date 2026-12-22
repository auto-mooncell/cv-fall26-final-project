"""Source context: render with a frozen video generator (MiniMax H3) while pinning latent tokens (Sec. 3.1).

The generator denoises a packed sequence of latent tokens (16x VAE, 2x2 patches = one token per 32 x 32 px cell of
its 768 x 1344 canvas) and takes one timestep per token. A binary token mask splits the tokens in two:
  pinned (m = 1): every token of the latent frames up to the edit, and every token whose cell the region R touches in
                  none of the frames of its latent group. They hold the latent of the edited clip (noised to
                  t = 0.999, i.e. sigma = 1e-3), are reset to it after every step, and carry that near-zero noise level
                  as their timestep, so the generator reads them as clean context.
  free   (m = 0): the tokens inside R after the edit. They start from noise and are denoised over the full schedule;
                  optionally they start from `free_start` (a video, e.g. the planned path) noised to `free_start_sigma`
                  and wait at that level until the schedule reaches it (Sec. 5).
Real video: region = R. PCVE-RigidBench: free_start = the planned video, free_start_sigma = 0.85.
No training and no extra conditioning input: the mask only decides what each token holds and which timestep it gets.

Requires a diffusers build that provides the MiniMax H3 transformer, VAE, scheduler and modular pipeline."""
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep, patchify_video_latents
from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition, get_qwen3vl_prompt_embeds
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    MINIMAX_H3_AUDIO_CHANNELS as AUDIO_CHANNELS, MINIMAX_H3_AUDIO_TAG as AUDIO_TAG, MINIMAX_H3_TEXT_TAG as TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG as VIDEO_TAG, align_num_frames, audio_latent_num_frames, video_latent_num_frames)

PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PINNED_T = 0.999                       # scheduler time of pinned tokens (t = 1 - sigma; 1 = clean)
CH, CW = 768, 1344                  # generator canvas
LH, LW = CH // 16, CW // 16         # latent grid 48 x 84
PATCH = (1, 2, 2)
FH, FW = LH // 2, LW // 2           # token grid 24 x 42


def load_generator(transformer_path, vae_repo, device="cuda"):
    tr = MiniMaxH3Transformer3DModel.from_pretrained(transformer_path, subfolder="transformer",
                                                     torch_dtype=torch.bfloat16).to(device).eval()
    vae = AutoencoderKLMiniMaxH3.from_pretrained(vae_repo, subfolder="vae").to(device).eval()
    return tr, vae


def encode_prompt(text, repo, device="cuda"):
    """Text -> (prompt_embeds, token tags) with the generator's own Qwen3-VL conditioner (hidden layer 50)."""
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    te = Qwen3VLForConditionalGeneration.from_pretrained(repo, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device).eval()
    proc = AutoProcessor.from_pretrained(repo, subfolder="processor")
    ids = proc.tokenizer(text, add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        emb = get_qwen3vl_prompt_embeds(te, proc, ids, {}, text_encoder_layer=50, device=device, dtype=torch.bfloat16)
    del te
    torch.cuda.empty_cache()
    return emb[0], torch.full((len(ids),), TEXT_TAG, dtype=torch.long)


def latent_frames_of(n_pix):
    """Pixel frames covered by each latent frame for 17 n + 5 frames -> 5 n + 2 latents: the first 5 frames give 2
    latents (frame 0 alone, then 1-4), every further 17 frames give 5 (proportional split)."""
    groups = [[0], [1, 2, 3, 4]]
    for c in range((n_pix - 5) // 17):
        s = 5 + 17 * c
        b = np.linspace(s, s + 17, 6).round().astype(int)
        groups += [list(range(b[k], b[k + 1])) for k in range(5)]
    return groups


def n_pinned_frames(T, t_e):
    """Number of leading pixel frames pinned whole: up to the end of the latent group that contains t_e."""
    groups = latent_frames_of(align_num_frames(T, 17, 5))
    return max(next(g for g in groups if t_e in g)) + 1


def _canvas(v):
    x = torch.from_numpy(v).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(CH, CW), mode="bicubic", align_corners=False).clamp(0, 255).round()
    return x.permute(1, 0, 2, 3)[None].to(torch.uint8)


def _tokens_touched(mask, idx, groups):
    """(T, h, w) bool pixel mask -> (L * FH * FW,) bool: a token is touched if the mask covers any pixel of its cell
    in any frame of its latent group."""
    z = torch.from_numpy(np.asarray(mask)[idx].astype(np.float32))[:, None]
    z = F.adaptive_max_pool2d(F.interpolate(z, size=(CH, CW), mode="nearest"), (FH, FW))[:, 0] > 0
    return torch.stack([z[g].any(0) for g in groups]).reshape(-1)


@torch.no_grad()
def render(tr, vae, emb, tags, edited, t_e, region=None, steps=50, seed=42, device="cuda", video_shift=12.0,
           audio_shift=3.0, free_start=None, free_start_sigma=None):
    """edited: (T, h, w, 3) uint8, the source with the edit carried through every frame (24 fps);
    region: (T, h', w') bool, True inside R (None: only the prefix is pinned, every later token is free).
    Returns the rendered clip, (T, 360, 640, 3) uint8."""
    T = len(edited)
    n_pin = n_pinned_frames(T, t_e)
    if region is None:       # nothing after the pinned frames is used, so hold the last pinned frame
        edited = np.concatenate([edited[:n_pin], np.repeat(edited[n_pin - 1:n_pin], T - n_pin, 0)])
    n_pix = align_num_frames(T, 17, 5)
    idx = np.concatenate([np.arange(T), np.full(n_pix - T, T - 1)])
    L = video_latent_num_frames(n_pix, 17, 5)
    groups = latent_frames_of(n_pix)
    assert len(groups) == L
    prefix = torch.tensor([max(g) < n_pin for g in groups])
    free = (~prefix)[:, None].expand(L, FH * FW).reshape(-1)
    if region is not None:
        free = free & _tokens_touched(region, idx, groups)
    c = encode_vae_condition(vae, _canvas(edited[idx]).to(device), PIXEL_MEAN, PIXEL_STD).to(device)
    n_audio = audio_latent_num_frames(n_pix)
    pos, ttags, vid_idx, aud_idx, txt_idx, _, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        tags, L, LH, LW, n_audio, PATCH, AUDIO_CHANNELS, AUDIO_TAG, VIDEO_TAG, keyframe_anchors=())
    pos, ttags, vid_idx, aud_idx, txt_idx = (x.to(device) for x in (pos, ttags, vid_idx, aud_idx, txt_idx))
    sch, asch = MiniMaxH3Scheduler(shift=video_shift), MiniMaxH3Scheduler(shift=audio_shift)
    sch.set_timesteps(steps + 1, device=device)
    asch.set_timesteps(steps + 1, device=device)
    g = torch.Generator(device).manual_seed(seed)
    pin = ~free.to(device)
    pinned = patchify_video_latents(sch.scale_noise(c, PINNED_T, torch.randn(c.shape, generator=g, device=device)), PATCH)
    rows = patchify_video_latents(torch.randn((1, 24, L, LH, LW), generator=g, device=device), PATCH)
    rows[pin] = pinned[pin]
    t_inj = None
    if free_start is not None:
        # snap to the first schedule point at or below the requested noise level
        t_inj = min(float(x) for x in sch.timesteps if float(x) >= 1.0 - float(free_start_sigma))
        lat = encode_vae_condition(vae, _canvas(free_start[idx]).to(device), PIXEL_MEAN, PIXEL_STD).to(device)
        inj = patchify_video_latents(sch.scale_noise(lat, t_inj, torch.randn(lat.shape, generator=g, device=device)), PATCH)
        rows[~pin] = inj[~pin]
    audio = torch.randn((n_audio * AUDIO_CHANNELS, 32), generator=g, device=device)
    seq = pos.shape[0]
    for t, at in zip(sch.timesteps, asch.timesteps):
        hold = t_inj is not None and float(t) < t_inj     # injected tokens wait at their noise level
        rt = torch.full((seq,), t_inj if hold else float(t), dtype=torch.float32, device=device)
        rt[vid_idx[pin]] = max(float(t), PINNED_T)           # pinned tokens: their own near-zero noise level
        rt[aud_idx] = float(at)
        ts, ti = torch.unique(rt, sorted=True, return_inverse=True)
        v, a = tr(hidden_states=rows[None], audio_hidden_states=audio[None], encoder_hidden_states=emb[None],
                  timestep=ts, timestep_indices=ti, token_tags=ttags, position_ids=pos, video_indices=vid_idx,
                  audio_indices=aud_idx, text_indices=txt_idx, return_dict=False)
        nxt = sch.step(v[0].float(), t, rows, return_dict=False)[0]   # always stepped, so the schedule advances
        if not hold:
            rows = nxt
        rows[pin] = pinned[pin]                           # reset pinned tokens after every step
        audio = asch.step(a[0].float(), at, audio, return_dict=False)[0]
    x = rows.reshape(1, L, FH, FW, 24, *PATCH).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, L, LH, LW)
    mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
    with torch.autocast("cuda", dtype=torch.float16):
        vid = vae.decode(x * std + mean, return_dict=False)[0]
    vid = vid.float() * torch.tensor(PIXEL_STD, device=device).view(1, -1, 1, 1, 1) + \
        torch.tensor(PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1)
    y = F.interpolate(vid[0].permute(1, 0, 2, 3)[:T], size=(360, 640), mode="bilinear", align_corners=False, antialias=True)
    return (y.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
