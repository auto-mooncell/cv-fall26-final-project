"""Paste-conditioned evaluation on PCVE-RigidBench ADD cases.

For each ADD case the inserted object's appearance and placement are taken from the ground-truth edited
render at the execution frame t_e (mask = pixels that differ from the source at t_e, cleaned), and
pasted into the source frames from t_e on -- the same "naive paste" interface the LoRA was trained on.
Methods written as PCVE predictions (predictions/<name>/videos/<scene>/<case>.mp4):
  paste_only        the naive paste itself (object appears, nothing reacts),
  vace13b_paste     VACE-1.3B zero-shot with paste video + mask (frames >= t_e),
  vace13b_lora      same with the LoRA from --lora.
Generation runs at 480x272, 12 fps, 49 frames (training setting); outputs are resized to the source
resolution and each frame is repeated twice to restore the 24 fps / 96-frame timeline of PCVE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image

ROOT = Path("/path/to/project")
EVAL = ROOT / "runs/pcve_eval_root"
W, H, T = 480, 272, 49
PROMPT = ("A realistic physics video. A new object is placed in the scene; the other objects keep their "
          "original motion until they reach it, then collide with it or are blocked by it.")


def read(path):
    return np.stack(list(iio.imiter(path)))  # T H W 3 uint8


def write(path, frames, fps=24):
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, frames, fps=fps, codec="libx264", quality=8)


def build_paste(src, tgt, t_e):
    diff = np.abs(src[t_e].astype(np.int16) - tgt[t_e].astype(np.int16)).max(-1) > 25
    diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    diff = cv2.dilate(diff, np.ones((5, 5), np.uint8)).astype(bool)
    paste = src.copy()
    paste[t_e:][:, diff] = tgt[t_e][diff]
    return paste, diff


def down(frames, t_e):
    """24 fps full-res -> 12 fps 480x272, 49 frames (pad by repeating the last frame)."""
    idx = list(range(0, frames.shape[0], 2))[:T]
    idx += [idx[-1]] * (T - len(idx))
    small = np.stack([cv2.resize(frames[i], (W, H), interpolation=cv2.INTER_AREA) for i in idx])
    return small, t_e // 2


def up(frames, n, size):
    big = np.stack([cv2.resize(f, size, interpolation=cv2.INTER_LINEAR) for f in frames])
    return np.repeat(big, 2, axis=0)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", action="append", default=[],
                    help="NAME=PATH[@SCALE] (repeatable); bare PATH -> vace13b_lora; SCALE = LoRA strength (default 1)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--no-zero-shot", action="store_true")
    ap.add_argument("--mask-mode", choices=("full", "oracle", "zone", "zblank", "sprite"), default="full",
                    help="full: mask = whole frames >= t_e; oracle: mask = GT-changed region (dilated) + pasted object "
                         "(upper bound, uses GT); zone: dynamic zone from source motion + paste (src/zone.py, no GT); "
                         "zblank: zone, but after --context frames the zone is blanked to grey so the source future "
                         "inside it is hidden (continuation, no copy shortcut); sprite: input = oracle-trajectory "
                         "sprite render (src/oracle_sprites.py), mask = its object region (renderer upper bound)")
    ap.add_argument("--context", type=int, default=4, help="zblank: unmasked context frames after t_e (12 fps)")
    ap.add_argument("--skip-paste-only", action="store_true")
    a = ap.parse_args()
    suffix = {"full": "", "oracle": "_oracle", "zone": "_zone", "zblank": f"_zblank{a.context}",
              "sprite": "_sprite"}[a.mask_mode]
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from zone import composite, zone_mask
    manifest = json.loads((EVAL / "benchmark_manifest.json").read_text())
    edits = [e for e in manifest["edits"] if e["edit_kind"] == "ADD"]

    from diffusers import WanVACEPipeline
    pipe = WanVACEPipeline.from_pretrained(ROOT / "weights/Wan2.1-VACE-1.3B-diffusers", torch_dtype=torch.bfloat16).to("cuda")
    variants = [] if a.no_zero_shot else [("vace13b_paste", None)]
    for spec in a.lora:
        name, path = spec.split("=", 1) if "=" in spec else ("vace13b_lora", spec)
        path, _, scale = path.partition("@")
        variants.append((name, (Path(path), float(scale or 1.0))))
    log = []
    for e in edits:
        src, tgt = read(EVAL / e["source_video"]), read(EVAL / e["edited_video"])
        t_e = int(e.get("applies_from_frame") or 0)
        paste, mask = build_paste(src, tgt, t_e)
        out = lambda name: EVAL / "predictions" / name / "videos" / e["scene"] / f"{e['case_id']}.mp4"
        if not a.skip_paste_only:
            write(out("paste_only"), paste)
        base = paste  # full-res video copied outside the region
        if a.mask_mode == "sprite":
            base = read(EVAL / "predictions/sprite_oracle/videos" / e["scene"] / f"{e['case_id']}.mp4")
        small, t_small = down(base, t_e)
        if a.mask_mode == "oracle":
            src_small, _ = down(src, t_e)
            tgt_small, _ = down(tgt, t_e)
            region = np.abs(tgt_small.astype(np.int16) - src_small.astype(np.int16)).max(-1) > 25
            region |= np.abs(small.astype(np.int16) - src_small.astype(np.int16)).max(-1) > 25  # pasted object
            region = np.stack([cv2.dilate(r.astype(np.uint8), np.ones((15, 15), np.uint8)) for r in region]).astype(bool)
            region[:t_small] = False
        elif a.mask_mode in ("zone", "zblank"):
            src_small, _ = down(src, t_e)
            region = zone_mask(src_small, small, t_small)
            if a.mask_mode == "zblank":
                ctx = min(t_small + a.context, T)
                region[:ctx] = False
                small = small.copy()
                small[region] = 127  # hide the source future inside the zone
        elif a.mask_mode == "sprite":
            region = np.load(ROOT / "runs/oracle_sprites" / f"{e['case_id']}_region.npy")
        for name, lora in variants:
            if lora is not None:
                pipe.load_lora_weights(lora[0], weight_name="pytorch_lora_weights.safetensors", adapter_name="insert")
                pipe.set_adapters(["insert"], adapter_weights=[lora[1]])
            video = [Image.fromarray(f) for f in small]
            if a.mask_mode != "full":
                m = [Image.fromarray(region[t].astype(np.uint8) * 255) for t in range(T)]
            else:
                m = [Image.fromarray(np.full((H, W), 255 if t >= t_small else 0, np.uint8)) for t in range(T)]
            for seed in a.seeds:
                gen = pipe(video=video, mask=m, prompt=PROMPT, negative_prompt="", height=H, width=W, num_frames=T,
                           num_inference_steps=a.steps, guidance_scale=5.0,
                           generator=torch.Generator("cuda").manual_seed(seed), output_type="np").frames[0]
                gen = (np.clip(gen, 0, 1) * 255).round().astype(np.uint8)
                tag = (name if len(a.seeds) == 1 else f"{name}_s{seed}") + suffix
                big = up(gen, src.shape[0], (src.shape[2], src.shape[1]))
                if a.mask_mode in ("zone", "zblank", "sprite"):  # outside the region: copy the full-res input exactly
                    big = composite(big, base, np.repeat(region, 2, axis=0)[: src.shape[0]])
                write(out(tag), big)
            if lora is not None:
                pipe.unload_lora_weights()
        log.append({"case": e["case_id"], "t_e": t_e, "paste_pixels": int(mask.sum())})
        print(log[-1], flush=True)
    (EVAL / "paste_eval_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
