"""Round 53 H3 arms (venv sgr_vdn_h3), f1 feeding as rounds 49-51 (frames 0..8 of the edited input pinned, frame 8 held):
  L   text only (state + layer text, the arm-L prompt.txt)
  KR  L + keep region: H3 tokens (32 px canvas cells) wholly inside runs/r53/region/<it>_keep.png are pinned to the held
      edited frame in EVERY latent frame, by the same per-row timestep pinning as the prefix (h3_edit / r24_h3)
  EF  L + end frame runs/r53/region/<it>_end.png through H3's L2VA last-keyframe rows (round 30); the prompt opens with
      the L2VA instruction line
  KE  KR + EF
Inputs: runs/r53/inputs_L/<it> (P141rm: runs/r49/inputs_L/P141rm). Out: runs/r53/h3_<arm>/<it>__<arm>_s<seed>.npz (gen).
Copies split work by claim files (RH.claim). Usage: r53_h3.py encode | r53_h3.py run --seeds 42,2,3 [--arms L,KR,EF,KE]"""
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
import r29_kf as K  # noqa: E402

H = RH.H
ROOT = Path("/path/to/project")
O = ROOT / "runs/r53"
IDS = list(json.load(open(O / "items.json"))) + ["P141rm"]
L2VA = "How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the 3.96-second mark of the target video."
ARMS = ("L", "KR", "EF", "KE")


def inp(it):
    return (ROOT / "runs/r49/inputs_L/P141rm") if it == "P141rm" else (O / "inputs_L" / it)


def encode():
    d = O / "prompts"
    d.mkdir(parents=True, exist_ok=True)
    RH.TAIL = RP.TAIL
    for it in IDS:
        txt = inp(it).joinpath("prompt.txt").read_text().strip()
        dst = d / f"{it}__plain.pt"
        if not dst.exists():   # the round-25 encoder path (prompt.txt + TAIL), as the f1 arms of rounds 49-51
            R25.INP, R25.OUT = inp(it).parent, O / "_enc"
            R25.OUT.mkdir(parents=True, exist_ok=True)
            R25.encode(R25.prompts_cl([it]), "prompts_cl")
            (O / "_enc" / "prompts_cl" / f"{it}.pt").rename(dst)
        dst = d / f"{it}__l2va.pt"
        if not dst.exists():
            prompt = L2VA + "\n" + txt + RP.TAIL
            subprocess.run([sys.executable, "src/inference/encode_keyframes.py", "--prompt", prompt,
                            "--last", str(O / "region" / f"{it}_end.png"), "--out", str(dst),
                            "--model_root", str(H.UP), "--vae_root", str(H.UP)], cwd=K.VENDOR, check=True)
            pr = torch.load(dst, map_location="cpu", weights_only=False)
            print(it, "l2va", pr["keyframe_anchors"], pr["height"], pr["width"], flush=True)
    print("encode done", flush=True)


def keep_tokens(it):
    """keep mask (544 x 960) -> (FH*FW,) bool: canvas cells (32 px) lying wholly inside the keep region"""
    from PIL import Image
    m = np.asarray(Image.open(O / "region" / f"{it}_keep.png").resize((H.CW, H.CH), Image.NEAREST)) > 127
    c = H.CH // H.FH
    return torch.from_numpy(m.reshape(H.FH, c, H.FW, c).all(axis=(1, 3)).reshape(-1))


@torch.no_grad()
def run_ch(tr, vae, emb, tags, cond, n_pin, steps, seed, dev, keep=None, kf_lat=None, anchors=(), video_shift=12.0,
           audio_shift=3.0):
    """r29_kf.run_kf with the keyframe block optional and an extra per-token pin mask (keep) over every latent frame"""
    T = len(cond)
    n_pix = RH.align_num_frames(T, 17, 5)
    idx = np.concatenate([np.arange(T), np.full(n_pix - T, T - 1)])
    L = RH.video_latent_num_frames(n_pix, 17, 5)
    groups = H.latent_frames_of(n_pix)
    pin_lat = torch.tensor([max(g) < n_pin for g in groups])
    pin_grid = pin_lat[:, None].expand(L, H.FH * H.FW).clone()
    if keep is not None:
        pin_grid |= keep[None]
    gen_tok = (~pin_grid).reshape(-1)
    cond_lat = RH.encode_vae_condition(vae, RH.canvas(cond[idx]).to(dev), H.PIXEL_MEAN, H.PIXEL_STD).to(dev)
    n_audio = RH.audio_latent_num_frames(n_pix)
    layout = RH.MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        tags, L, H.LH, H.LW, n_audio, H.PATCH, RH.AUDIO_CHANNELS, RH.AUDIO_TAG, RH.VIDEO_TAG,
        keyframe_anchors=tuple(anchors) if kf_lat is not None else ())
    pos, ttags, vid_idx, aud_idx, txt_idx, n_c, _ = layout
    pos, ttags, vid_idx, aud_idx, txt_idx = (x.to(dev) for x in (pos, ttags, vid_idx, aud_idx, txt_idx))
    sch, asch = RH.MiniMaxH3Scheduler(shift=video_shift), RH.MiniMaxH3Scheduler(shift=audio_shift)
    sch.set_timesteps(steps + 1, device=dev)
    asch.set_timesteps(steps + 1, device=dev)
    g = torch.Generator(dev).manual_seed(seed)
    pinned = RH.patchify_video_latents(sch.scale_noise(cond_lat, H.PIN_T, torch.randn(cond_lat.shape, generator=g, device=dev)), H.PATCH)
    rows = RH.patchify_video_latents(torch.randn((1, 24, L, H.LH, H.LW), generator=g, device=dev), H.PATCH)
    pin_v = ~gen_tok.to(dev)
    rows[pin_v] = pinned[pin_v]
    if kf_lat is not None:
        kf = kf_lat.to(dev, torch.float32)
        kf_rows = RH.patchify_video_latents(sch.scale_noise(kf, H.PIN_T, torch.randn(kf.shape, generator=g, device=dev)), H.PATCH)
        assert kf_rows.shape[0] == n_c, (kf_rows.shape, n_c)
        rows = torch.cat([kf_rows, rows])
        pin = torch.cat([torch.ones(n_c, dtype=torch.bool, device=dev), pin_v])
    else:
        n_c = 0
        pin = pin_v
    held = rows.clone()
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


def run(seeds, arms, steps=50):
    js = [(s, a, it) for s in seeds for a in arms for it in IDS
          if not (O / f"h3_{a}" / f"{it}__{a}_s{s}.npz").exists()]
    print("todo", len(js), flush=True)
    if not js:
        return
    dev = "cuda"
    tr = RH.MiniMaxH3Transformer3DModel.from_pretrained(H.BASE, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev).eval()
    vae = RH.AutoencoderKLMiniMaxH3.from_pretrained(H.UP, subfolder="vae").to(dev).eval()
    for s, a, it in js:
        out = O / f"h3_{a}"
        out.mkdir(parents=True, exist_ok=True)
        dst = out / f"{it}__{a}_s{s}.npz"
        if dst.exists() or not RH.claim(dst):
            continue
        none = R25.read(inp(it) / "none.mp4")
        t_e = json.load(open(inp(it) / "meta.json"))["t_e"]
        T = len(none)
        groups = H.latent_frames_of(RH.align_num_frames(T, 17, 5))
        hold = max(next(gr for gr in groups if t_e in gr)) + 1
        cond = np.concatenate([none[:hold], np.repeat(none[hold - 1:hold], T - hold, 0)])
        ef = a in ("EF", "KE")
        pr = torch.load(O / "prompts" / f"{it}__{'l2va' if ef else 'plain'}.pt", map_location="cpu", weights_only=False)
        emb, tags = pr["prompt_embeds"].to(dev, torch.bfloat16), pr["text_token_tags"]
        keep = keep_tokens(it) if a in ("KR", "KE") else None
        t0 = time.time()
        gen = run_ch(tr, vae, emb, tags, cond, hold, steps, s, dev, keep=keep,
                     kf_lat=pr["condition_latents"][0] if ef else None, anchors=pr.get("keyframe_anchors", ()))
        np.savez_compressed(str(dst)[:-4] + ".tmp.npz", gen=gen, t_e=t_e, pinned_frames=hold)
        Path(str(dst)[:-4] + ".tmp.npz").rename(dst)
        print(it, a, s, f"hold {hold}", f"keep_tok {int(keep.sum()) if keep is not None else 0}", f"{time.time() - t0:.0f} s",
              flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--seeds", default="42,2,3")
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    encode() if a.step == "encode" else run([int(x) for x in a.seeds.split(",")], a.arms.split(","))
