"""Round 112w (second generator, paper item 7): the SAME PCVE context given to Wan2.1-VACE-14B instead of MiniMax H3.
Per case (r104 inputs): video = the edited video E (e_full.mp4) with the FREE pixels greyed (VACE generates them, the
analog of H3's free tokens); mask = the r104 zone (white = generate; frames before t_e and everything outside the zone
are kept); text = the same prompt.txt; 832x480, 97 frames (96 used), 30 steps (reduced, as the round-70 VACE baseline),
seed 42. Output in H3's npz format (gen 96 x 360 x 640, t_e, pinned_frames) so r104 compose + PCVE eval apply unchanged.
usage (cosmos25 + cv_headless): r112_vace.py INPUTS_DIR ZONES_DIR FREE_DIR OUT_DIR   (several copies share the list)"""
import json, os, sys, time
from pathlib import Path
import av, numpy as np, torch
from PIL import Image

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
MODEL = R / "weights/Wan2.1-VACE-14B-diffusers"
NEG = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, "
       "worst quality, low quality, JPEG compression residue, ugly, incomplete, deformed, disfigured, messy background")
W, H, NF, STEPS = 832, 480, 97, 30
inp, zd, fd, out = (R / a for a in sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)


def frames(p):
    with av.open(str(p)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def unpack(p, key):
    return np.unpackbits(np.load(p)[key])[: 96 * 360 * 640].reshape(96, 360, 640).astype(bool)


pipe = None
for d in sorted(inp.iterdir()):
    i = d.name
    dst = out / f"{i}__f1_s42.npz"
    claim = out / f"{i}.claim"
    if dst.exists() or not (d / "meta.json").exists():
        continue
    try:
        fdsc = os.open(str(claim), os.O_CREAT | os.O_EXCL)
        os.close(fdsc)
    except FileExistsError:
        continue
    if pipe is None:
        from diffusers import AutoencoderKLWan, WanVACEPipeline
        vae = AutoencoderKLWan.from_pretrained(str(MODEL), subfolder="vae", torch_dtype=torch.float32)
        pipe = WanVACEPipeline.from_pretrained(str(MODEL), vae=vae, torch_dtype=torch.bfloat16).to("cuda")
        pipe.set_progress_bar_config(disable=True)
    t0 = time.time()
    t_e = int(json.load(open(d / "meta.json"))["t_e"])
    E = frames(d / "e_full.mp4")[:96]
    z = unpack(zd / f"{i}.npz", "zone")
    fr = unpack(fd / f"{i}.npz", "free") if (fd / f"{i}.npz").exists() else np.zeros_like(z)
    video, mask = [], []
    for k in range(NF):
        kk = min(k, 95)
        f = np.asarray(Image.fromarray(E[kk]).resize((W, H), Image.BICUBIC)).copy()
        zk = np.asarray(Image.fromarray(z[kk].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
        fk = np.asarray(Image.fromarray(fr[kk].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
        if kk < t_e:
            zk[:] = False
        f[fk & zk] = 128
        video.append(Image.fromarray(f))
        mask.append(Image.fromarray(zk.astype(np.uint8) * 255))
    prompt = (d / "prompt.txt").read_text().strip()
    g = pipe(video=video, mask=mask, prompt=prompt, negative_prompt=NEG, height=H, width=W, num_frames=NF,
             num_inference_steps=STEPS, generator=torch.Generator("cuda").manual_seed(42), output_type="np").frames[0]
    gen = np.stack([np.asarray(Image.fromarray((np.asarray(x) * 255).round().clip(0, 255).astype(np.uint8)).resize(
        (640, 360), Image.BICUBIC)) for x in g[:96]])
    np.savez_compressed(str(dst)[:-4] + ".tmp.npz", gen=gen, t_e=t_e, pinned_frames=t_e)
    os.replace(str(dst)[:-4] + ".tmp.npz", dst)
    print(i, f"{time.time() - t0:.0f} s", flush=True)
