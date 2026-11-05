"""Round 26 (2026-11-04, H3 is fine by eye; its failures come from the insert: not in the scene's layer, too small,
too abstract). Insert-size ladder on 6 single-mover table clips.
Question: once the box really sits in the scene (Qwen-Image-2.1 draws it into frame t, its own contact shadow), does
H3's reaction rate rise with the box's size?  One variable: size (S = the round-24/25 box, 70 x 90 px at 1280 x 720;
M = 1.6x; L = 2.4x), same position (bottom-centre anchored on the ball's ground-contact line), same prompt text, same
seeds. Steps (venv artref312):
  layout -> runs/r26/items.json + runs/r26/layout.jpg : ball track on src24 (median background, largest moving blob),
            the box centre x and contact y set by hand (MAN) from the tracked contact dots,
            bottom y = the ball's contact y there + 0.15 h (footprint centred on the contact line)
  edit   -> runs/r26/edits/<id>.png (+ _raw, _in) exactly as scripts/r24_edit.py (red rectangle, Qwen edit, feathered
            paste of the region x 1.5)"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r24_edit as E  # noqa: E402

OUT = R / "runs/r26"
CLIPS = {"duck": ("piq_ball_hits_duck_center", 18), "nothing": ("piq_ball_hits_nothing_center", 18),
         "ramp": ("piq_ball_ramp_center", 16), "train": ("piq_ball_train_center", 16),
         "front": ("piq_roll_front_box_center", 14), "glass": ("piq_ball_rolls_on_glass_center", 8)}
SIZES = {"S": 1.0, "M": 1.6, "L": 2.4}
W0, H0 = 70, 90
# box bottom-centre x and the ball's ground-contact y there (1280 x 720), from the first layout pass (automatic placement put
# the boxes at the right edge, and the tracker followed the duck / background / resting balls in duck, ramp, train);
# nothing / train / glass moved right after the first input check: the ball overlapped the L box in the pinned frames 10-11
MAN = {"duck": (620, 303), "nothing": (540, 300), "ramp": (500, 295), "train": (520, 295), "front": (600, 334), "glass": (650, 390)}
EDIT = ("Add a brown cardboard box standing upright on the table inside the red rectangle, filling the rectangle, with a "
        "soft contact shadow and lighting matching the scene. Remove the red rectangle. Change nothing else.")


def track(v, t0, n=88):
    from scipy import ndimage as nd
    bg = np.median(v[::2], 0)
    pts, prev = {}, None
    for k in range(t0, min(len(v), t0 + n)):
        m = np.abs(v[k].astype(np.float32) - bg).max(-1) > 40
        m = nd.binary_opening(m, np.ones((3, 3)))
        lab, nl = nd.label(m)
        if nl == 0:
            continue
        best = None
        for j, sl in enumerate(nd.find_objects(lab), 1):
            ys, xs = np.nonzero(lab[sl] == j)
            a = len(ys)
            if a < 150 or a > 30000:
                continue
            cx, cy, yb = xs.mean() + sl[1].start, ys.mean() + sl[0].start, np.percentile(ys, 97) + sl[0].start
            d = 0 if prev is None else np.hypot(cx - prev[0], cy - prev[1])
            score = -a if prev is None else d - 0.0005 * a
            if prev is not None and d > 120:
                continue
            if best is None or score < best[0]:
                best = (score, cx, cy, yb, np.sqrt(a / np.pi))
        if best:
            prev = best[1:3]
            pts[k] = tuple(float(x) for x in best[1:])
    return pts


def layout():
    OUT.mkdir(parents=True, exist_ok=True)
    items, sheets = [], []
    scenes = json.load(open(R / "runs/r24/items.json"))["clips"]
    for name, (clip, t_e) in CLIPS.items():
        v = E.src24(clip)
        t = int(round(t_e * 24 / 30))
        pts = track(v, t)
        ks = sorted(pts)
        x_t, _, _, r_t = pts[ks[0]]
        cx, yc = MAN[name]  # read off the layout sheet (tracked contact dots; the 25h on-path regions where tracking failed)
        kk = min(ks, key=lambda k: abs(pts[k][0] - cx))
        reach = kk - t
        im = Image.fromarray(v[t]).convert("RGB")
        d = ImageDraw.Draw(im)
        for k in ks:
            x, y, yb, r = pts[k]
            d.ellipse([x - 3, yb - 3, x + 3, yb + 3], fill=(255, 255, 0) if k < kk else (0, 255, 255))
        for sz, f in SIZES.items():
            w, h = W0 * f, H0 * f
            yb = yc + 0.15 * h
            reg = [int(round(cx - w / 2)), int(round(yb - h)), int(round(cx + w / 2)), int(round(yb))]
            d.rectangle(reg, outline={"S": (255, 0, 0), "M": (0, 255, 0), "L": (0, 128, 255)}[sz], width=3)
            items.append({"id": f"{name}_{sz}", "clip": clip, "op": "add", "t_e": t_e, "region": reg, "edit": EDIT,
                          "size": sz, "reach_frames": int(reach), "contact_y": round(yc, 1), "cx": round(cx, 1)})
        d.text((10, 10), f"{name} t24 {t} track {len(ks)} pts, ball reaches box x {reach} frames after t", fill=(255, 255, 255))
        sheets.append(im.resize((640, 360)))
        print(name, clip, "t24", t, "pts", len(ks), "cx", round(cx), "yc", round(yc), "reach", reach, "r", round(r_t), flush=True)
    json.dump({"clips": scenes, "items": items}, open(OUT / "items.json", "w"), indent=1)
    g = Image.new("RGB", (1280, 360 * 3))
    for i, s in enumerate(sheets):
        g.paste(s, ((i % 2) * 640, (i // 2) * 360))
    g.save(OUT / "layout.jpg", quality=88)


def edit(seed=42):
    import torch
    from diffusers import QwenImage21Pipeline
    spec = json.load(open(OUT / "items.json"))["items"]
    (OUT / "edits").mkdir(parents=True, exist_ok=True)
    todo = [i for i in spec if not (OUT / "edits" / f"{i['id']}.png").exists()]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    pipe = QwenImage21Pipeline.from_pretrained(E.QI, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for it in todo:
        v = E.src24(it["clip"])
        t24 = int(round(it["t_e"] * 24 / 30))
        fr = Image.fromarray(v[t24])
        ann = fr.copy()
        ImageDraw.Draw(ann).rectangle(it["region"], outline=(255, 0, 0), width=4)
        ann.save(OUT / "edits" / f"{it['id']}_in.png")
        out = pipe(prompt=it["edit"], image=ann, num_inference_steps=40,
                   generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        out.save(OUT / "edits" / f"{it['id']}_raw.png")
        out = np.asarray(out.convert("RGB").resize((1280, 720), Image.LANCZOS), dtype=np.float32)
        m = E.paste_mask(it["region"], scale=1.5)
        res = (m * out + (1 - m) * np.asarray(fr, dtype=np.float32)).round().clip(0, 255).astype(np.uint8)
        Image.fromarray(res).save(OUT / "edits" / f"{it['id']}.png")
        print(it["id"], "t24", t24, flush=True)


if __name__ == "__main__":
    {"layout": layout, "edit": edit}[sys.argv[1]]()
