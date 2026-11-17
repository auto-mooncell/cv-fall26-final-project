"""Round 137 = round 133 with the mask of frame 11 held fixed in every frame (VACE as a user runs it: one region, no tracker;
pre-registered 7f1b22d). Everything else as round 133:
Round 133 (the moving-camera additions were compared with Kiwi-Edit only): Wan2.1-VACE-14B (round-51 settings:
mask video-to-video, 832x480, 81 frames, Wan negative prompt, the added object's crop as reference image) on the 64 additions
(round 58f 30 + round 69 34). Per frame mask = where the plain paste (arm C) differs from the source (> 12 grey levels,
opened, dilated 15 px), i.e. where the object must appear as the camera moves; inside it the source is grey (VACE's input
convention); text = the OpenVE-style instruction every arm got. Seed 42.
-> runs/r133/vace/<id>__s42.npz (gen, 81 x 544 x 960). Copies split by claims."""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch, cv2
from PIL import Image
R = Path("/path/to/project")
MODEL = R / "weights/Wan2.1-VACE-14B-diffusers"
sys.path.insert(0, str(R / "scripts"))
import r51_vace as V  # noqa: E402
OUT = R / "runs/r137/vace_std"
W, H = 832, 480


def items():
    for base in ("runs/r58f", "runs/r69/add"):
        for k, v in sorted(json.load(open(R / base / "items.json")).items()):
            yield k, v, R / base


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = None
    for k, v, base in items():
        dst = OUT / f"{k}__s42.npz"
        claim = Path(str(dst) + ".claim")
        if dst.exists():
            continue
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        if pipe is None:
            from diffusers import AutoencoderKLWan, WanVACEPipeline
            vae = AutoencoderKLWan.from_pretrained(str(MODEL), subfolder="vae", torch_dtype=torch.float32)
            pipe = WanVACEPipeline.from_pretrained(str(MODEL), vae=vae, torch_dtype=torch.bfloat16).to("cuda")
            pipe.set_progress_bar_config(disable=True)
        t0 = time.time()
        src = np.load(base / "src" / f"{k}.npy")
        cp = np.load(base / "C" / f"{k}.npz")["gen"]
        diff = (np.abs(cp.astype(np.int16) - src.astype(np.int16)).max(-1) > 12).astype(np.uint8)
        k3, k31 = np.ones((3, 3), np.uint8), np.ones((31, 31), np.uint8)
        m = np.stack([cv2.dilate(cv2.morphologyEx(f, cv2.MORPH_OPEN, k3), k31) > 0 for f in diff])
        area = (diff > 0).sum((1, 2))
        m = np.repeat(m[11:12], len(m), 0)          # round 137: fixed frame-11 mask
        t = int(area.argmax())
        ys, xs = np.nonzero(diff[t])
        ref = Image.fromarray(cp[t][max(0, ys.min() - 12):ys.max() + 12, max(0, xs.min() - 12):xs.max() + 12]) if len(xs) else None
        video, mask = [], []
        for f, mk in zip(src, m):
            mk2 = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
            g = np.asarray(Image.fromarray(f).resize((W, H), Image.BICUBIC)).copy()
            g[mk2] = 128
            video.append(Image.fromarray(g)); mask.append(Image.fromarray(mk2.astype(np.uint8) * 255))
        kw = {"reference_images": [ref]} if ref is not None else {}
        out = pipe(video=video, mask=mask, prompt=v["prompt"], negative_prompt=V.NEG, height=H, width=W, num_frames=len(video),
                   generator=torch.Generator("cuda").manual_seed(42), output_type="np", **kw).frames[0]
        vid = (np.asarray(out) * 255).round().clip(0, 255).astype(np.uint8)
        vid = np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BICUBIC)) for f in vid])
        np.savez_compressed(dst, gen=vid)
        claim.unlink(missing_ok=True)
        print(k, "vace", vid.shape, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
