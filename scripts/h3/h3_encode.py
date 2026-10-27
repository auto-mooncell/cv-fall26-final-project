"""Round 20 E8: H3 latents of training pseudo-pairs for train_h3_lora.py, encoded once (the 33B training step must not
also run the 10 GB VAE). Per pair, OUT/{stem}.npz: cond, target (24 x L x 48 x 84 fp16, normalised as h3_edit.py),
gen (L*24*42 bool: rows the zone touches, as h3_edit.py). Zones from h3_prep_zone.py (ZONE_DIR).
Usage (venv sgr_vdn_h3): h3_encode.py OUT ZONE_DIR SHARD NSH PAIR.npz [...]"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import h3_edit as H  # noqa: E402
from diffusers import AutoencoderKLMiniMaxH3  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import align_num_frames, video_latent_num_frames  # noqa: E402


def frames_index(T):
    idx = np.repeat(np.arange(T), 2)
    n_pix = align_num_frames(len(idx), 17, 5)
    return np.concatenate([idx, np.full(n_pix - len(idx), T - 1)]), n_pix


def gen_rows(zone, idx, n_pix):
    groups = H.latent_frames_of(n_pix)
    z = torch.from_numpy(zone[idx].astype(np.float32))[:, None]
    z = F.adaptive_max_pool2d(F.interpolate(z, size=(H.CH, H.CW), mode="nearest"), (H.FH, H.FW))[:, 0] > 0
    return torch.stack([z[g].any(0) for g in groups]).reshape(-1).numpy()


def main():
    out, zdir, shard, nsh = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    pairs = sorted(map(Path, sys.argv[5:]))[shard::nsh]
    out.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKLMiniMaxH3.from_pretrained(H.UP, subfolder="vae").to("cuda").eval()
    t0 = time.time()
    for k, f in enumerate(pairs):
        o = out / f"{f.stem}.npz"
        if o.exists():
            continue
        d = np.load(f)
        T = len(d["cond"])
        zone = np.unpackbits(np.load(zdir / f"{f.stem}.npz")["zone"])[: d["cond"].size // 3].reshape(d["cond"].shape[:3]).astype(bool)
        idx, n_pix = frames_index(T)
        lat = {}
        with torch.no_grad():
            for key in ("cond", "target"):
                lat[key] = encode_vae_condition(vae, H.to_canvas(d[key][idx]).cuda(), H.PIXEL_MEAN, H.PIXEL_STD)[0].half().numpy()
        assert lat["cond"].shape[1] == video_latent_num_frames(n_pix, 17, 5)
        tmp = out / f"{f.stem}.tmp.npz"
        np.savez(tmp, cond=lat["cond"], target=lat["target"], gen=gen_rows(zone, idx, n_pix), t_e=int(d["t_e"]))
        tmp.rename(o)
        if k % 20 == 0:
            print(f"{k + 1}/{len(pairs)} {(time.time() - t0) / (k + 1):.1f} s/pair", flush=True)


if __name__ == "__main__":
    main()
