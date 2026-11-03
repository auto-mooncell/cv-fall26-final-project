"""Round 24: edit frame t of real clips with Qwen-Image-2.1 (zero-shot), for the fair zero-shot pipeline check.
Per item (runs/r24/items.json): the clip is resampled 30 -> 24 fps (H3's rate) and cached as runs/r24/src24/{clip}.npy
(T x 720 x 1280 x 3 uint8); t24 = round(t_e * 24 / fps). The frame at t24 gets a red rectangle on the item's region,
Qwen-Image-2.1 edits it with the item's prompt, and only the region dilated by 50 % (120 % for replace; feathered) is pasted back onto the
original frame, so every pixel outside it is the real frame. Out: runs/r24/edits/{id}.png (+ {id}_raw.png, the full
model output, and {id}_in.png, the annotated input). Skips items that exist.
Usage (venv artref312): r24_edit.py [--only id,id] [--seed 42];  cache only: r24_edit.py --cache (any python with imageio)"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
CLIPS = R / "data/real_eval/clips"
OUT = R / "runs/r24"
QI = "/path/to/artref/models/Qwen/Qwen-Image-2.1"


def src24(clip):
    p = OUT / "src24" / f"{clip}.npy"
    if p.exists():
        return np.load(p)
    import imageio.v3 as iio  # only needed to build the cache (run once with a python that has imageio)
    v = iio.imread(CLIPS / f"{clip}.mp4")
    fps = 30.0
    n24 = int(len(v) * 24 / fps)
    idx = np.clip(np.round(np.arange(n24) * fps / 24).astype(int), 0, len(v) - 1)
    v = v[idx]
    if v.shape[1:3] != (720, 1280):
        v = np.stack([np.array(Image.fromarray(x).resize((1280, 720), Image.BICUBIC)) for x in v])
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, v)
    return v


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


def paste_mask(region, scale=1.5, feather=6):
    x0, y0, x1, y1 = region
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * scale, (y1 - y0) * scale
    m = Image.new("L", (1280, 720), 0)
    ImageDraw.Draw(m).rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], fill=255)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(feather)), dtype=np.float32)[..., None] / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(OUT / "items.json"))
    if a.cache:
        for c in spec["clips"]:
            print(c, src24(c).shape, flush=True)
        return
    items = [i for i in spec["items"] if not a.only or i["id"] in a.only.split(",")]
    (OUT / "edits").mkdir(parents=True, exist_ok=True)
    todo = [i for i in items if not (OUT / "edits" / f"{i['id']}.png").exists()]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    from diffusers import QwenImage21Pipeline
    pipe = QwenImage21Pipeline.from_pretrained(QI, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for it in todo:
        if (OUT / "edits" / f"{it['id']}.png").exists() or not claim(OUT / "edits" / f"{it['id']}.png"):
            continue
        v = src24(it["clip"])
        t24 = int(round(it["t_e"] * 24 / 30))
        fr = Image.fromarray(v[t24])
        ann = fr.copy()
        ImageDraw.Draw(ann).rectangle(it["region"], outline=(255, 0, 0), width=4)
        ann.save(OUT / "edits" / f"{it['id']}_in.png")
        out = pipe(prompt=it["edit"], image=ann, num_inference_steps=40,
                   generator=torch.Generator("cuda").manual_seed(a.seed)).images[0]
        out.save(OUT / "edits" / f"{it['id']}_raw.png")
        out = np.asarray(out.convert("RGB").resize((1280, 720), Image.LANCZOS), dtype=np.float32)
        m = paste_mask(it["region"], scale=2.2 if it["op"] == "replace" else 1.5)  # replacements may be larger
        res = (m * out + (1 - m) * np.asarray(fr, dtype=np.float32)).round().clip(0, 255).astype(np.uint8)
        Image.fromarray(res).save(OUT / "edits" / f"{it['id']}.png")
        print(it["id"], "t24", t24, flush=True)


if __name__ == "__main__":
    main()
