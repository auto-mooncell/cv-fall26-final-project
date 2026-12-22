"""End-to-end routing for one addition or removal (Sec. 3.2).

  1. edit frame t_e and carry the edit through the clip (edit.py);
  2. decide from the source tracks whether the edit has a consequence (consequence.py);
  3. render by one of three routes:
       null addition       -> the camera-compensated paste, with the source's hands composited back (hands.py);
       null removal        -> a video remover (remove.py); its mask is the object's track plus the pixels the edit changed;
       edit with a consequence -> the generator with the source context and the consequence text (render.py).

Usage:
  python -m video_edit.pipeline --src clip.mp4 --edit edit.json --out out_dir [--moving-camera] [--pin start]
edit.json:
  {"kind": "remove" | "add", "box": [x0, y0, x1, y1],      # in frame t_e at 960 x 544
   "instruction": "...",                                     # for the image editor
   "edit_words": "removed the ...",                          # neutral words for the vision-language model
   "mover": "the ball",                                      # the object that moves in the source
   "t_e": 11}
Model locations are command-line options (see --help)."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import consequence as C
from . import edit as E
from .region import affected_region
from .videoio import read_video, write_video


def _resize(v, w, h):
    return np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.LANCZOS)) for f in v])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--edit", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--moving-camera", action="store_true")
    ap.add_argument("--pin", choices=["region", "start"], default="region",
                    help="region: pin the frames up to the edit and everything outside R; start: only the frames up to the edit")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--image-editor", default="Qwen/Qwen-Image-2.1")
    ap.add_argument("--vlm", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--captioner", default="Qwen/Qwen3-VL-32B-Instruct")
    ap.add_argument("--generator-transformer", required=True, help="MiniMax H3 transformer (diffusers layout)")
    ap.add_argument("--generator-repo", default="MiniMaxAI/MiniMax-H3", help="VAE and text encoder of the generator")
    ap.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--sam2-checkpoint", default="checkpoints/sam2.1_hiera_large.pt")
    a = ap.parse_args()
    spec = json.load(open(a.edit))
    t_e = int(spec.get("t_e", 11))
    a.out.mkdir(parents=True, exist_ok=True)
    src = _resize(read_video(a.src), E.W, E.H)

    # 1. edit as pixels
    import torch
    from diffusers import DiffusionPipeline
    pipe = DiffusionPipeline.from_pretrained(a.image_editor, torch_dtype=torch.bfloat16).to("cuda")
    edited_frame = E.edit_frame(pipe, src[t_e], spec["box"], spec["instruction"], seed=a.seed)
    del pipe
    torch.cuda.empty_cache()
    mask = E.box_mask(spec["box"])
    Hs = E.camera_maps(src, t_e) if a.moving_camera else None
    edited = E.warp_paste(src, edited_frame, mask, Hs) if Hs is not None else E.paste_static(src, edited_frame, mask)
    write_video(a.out / "edited.mp4", edited)

    # 2. consequence or not, from the source tracks
    from .track import Detector, Tracker, track_mover
    det, trk = Detector(), Tracker(a.sam2_config, a.sam2_checkpoint)
    mover = track_mover(det, trk, src, spec["mover"], spec["box"], t_e)
    tracks = [mover] if mover is not None else []
    if spec["kind"] == "remove":
        removed = trk(src, t_e, spec["box"])
        tracks.append(removed)
        hit = C.hit_from_mover(removed, mover, t_e)
        if hit is None:
            if Hs is not None:
                st, ok = E.stabilize(src, Hs)
                rm_st = E.stabilize(np.repeat(removed[..., None].astype(np.uint8) * 255, 3, -1), Hs)[0][..., 0] > 127
                hit = C.hit_from_object_track(st, rm_st, t_e, ok=ok)
            else:
                hit = C.hit_from_object_track(src, removed, t_e)
        contact_s = None
    else:
        added = C.added_object_mask(edited[t_e], src[t_e])
        if not added.any():
            raise SystemExit("the image edit changed nothing in frame t_e; redo the edit")
        if Hs is not None:
            st, ok = E.stabilize(src, Hs)
            contact_s = C.contact_time(st, added, t_e, ok=ok)
        else:
            contact_s = C.contact_time(src, added, t_e)
        hit = contact_s is not None
    json.dump({"consequence": bool(hit), "contact_s": contact_s}, open(a.out / "route.json", "w"))

    # 3. render
    if not hit and spec["kind"] == "add":
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from .hands import composite_hands, hand_masks
        sam = SAM2ImagePredictor(build_sam2(a.sam2_config, a.sam2_checkpoint, device="cuda"))
        write_video(a.out / "result.mp4", composite_hands(edited, src, hand_masks(src, det, sam)))
        return
    if not hit:
        mask = removed | E.changed_pixels(src, edited)
        np.savez_compressed(a.out / "remover_mask.npz", mask=np.packbits(mask.reshape(len(mask), -1), axis=1),
                            shape=np.array(mask.shape))
        print("null removal: now run video_edit.remove on the source clip with remover_mask.npz")
        return
    del det, trk
    torch.cuda.empty_cache()
    cap = C.VLM(a.captioner, kind="qwen3-vl")
    camera = (C.MOVING_CAMERA if a.moving_camera else C.FIXED_CAMERA)
    scene = C.state_line(cap, edited[t_e], camera=camera)
    del cap
    vlm = C.VLM(a.vlm, kind="qwen3.5")
    text = C.consequence_text(vlm, edited, src, scene, spec["edit_words"],
                              insertion=spec["kind"] == "add", mover=spec["mover"], contact_s=contact_s)
    del vlm
    torch.cuda.empty_cache()
    prompt = scene + " " + text + C.PROMPT_SUFFIX
    (a.out / "prompt.txt").write_text(prompt)
    R = affected_region(src, t_e, spec["box"], Hs=Hs, track_masks=tracks) if a.pin == "region" else None
    from . import render as G
    emb, tags = G.encode_prompt(prompt, a.generator_repo)
    tr, vae = G.load_generator(a.generator_transformer, a.generator_repo)
    out = G.render(tr, vae, emb.to("cuda", torch.bfloat16), tags, edited, t_e, region=R, steps=a.steps, seed=a.seed)
    write_video(a.out / "result.mp4", out)


if __name__ == "__main__":
    main()
