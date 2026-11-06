"""Round 31 part B inputs: the outcome carried by the pinned frames, neutral round-28 prompt (outcome-free).
  b1  arrow: red arrow(s) on all 12 pinned frames of none.mp4 (oracle direction, read from runs/r31/grid_*.jpg, 960x544
      coords); prompt + "A red arrow drawn on the image shows the direction of motion."      -> runs/r31/inputs_b1/
  b2  onset: strikes = the real window moved later so contact + first reaction frames are pinned (duck_hit +8, ball_train
      +6 frames at 24 fps); cups = window moved +4, the last 3 pinned frames show the ball stopped at the cup (source frame
      at contact, no cup) and the pasted cup tipped 5 / 10 / 15 deg about its bottom-right corner          -> inputs_b2/
  b3  no gripper (GPU, venv cosmos25): Qwen-Image-2.1 removes the grippers from each pinned frame; pixels are replaced
      only inside the top band where the grippers are and where the edit changed them           -> inputs_b3/
Writes runs/r31/check_b{1,2,3}.jpg (pinned frames 0 4 8 9 10 11).  Usage: python r31_embed.py b1|b2|b3"""
import json
import math
import os
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
I28 = R / "runs/r28/inputs"
O = R / "runs/r31"
ARROWS = {  # pair: [(x0, y0, x1, y1), ...]
    "A_ball_train": [(625, 206, 900, 214)],
    "A_ball_block_fall": [(282, 285, 284, 385), (765, 300, 815, 350)],
    "A_duck_box_fall": [(473, 185, 478, 330)],
    "A_stack_release": [(640, 330, 700, 405), (598, 318, 572, 410)],
    "A_duck_hit": [(690, 195, 778, 108), (735, 232, 795, 232)],
    "B_cup_duck": [(482, 205, 566, 236)],
    "B_cup_train": [(402, 200, 486, 236)],
}
ARROW_LINE = " A red arrow drawn on the image shows the direction of motion."


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def write(p, v, fps=24):
    with av.open(str(p), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = v.shape[2], v.shape[1], "yuv420p"
        st.options = {"crf": "10"}
        for f in v:
            for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


def save(sub, pair, none, prompt, meta, src=None):
    d = O / sub / pair
    d.mkdir(parents=True, exist_ok=True)
    write(d / "none.mp4", none)
    if src is None:
        if not (d / "src.mp4").exists():
            os.symlink((I28 / pair / "src.mp4").resolve(), d / "src.mp4")
    else:
        write(d / "src.mp4", src)
    (d / "prompt.txt").write_text(prompt)
    json.dump(meta, open(d / "meta.json", "w"))


def sheet(sub, rows):
    ims = [np.concatenate([np.asarray(Image.fromarray(v[k]).resize((320, 181))) for k in (0, 4, 8, 9, 10, 11)], 1) for v in rows]
    Image.fromarray(np.concatenate(ims, 0)).save(O / f"check_{sub}.jpg", quality=85)


def arrow(im, x0, y0, x1, y1, col=(230, 20, 20), w=9):
    d = ImageDraw.Draw(im)
    a = math.atan2(y1 - y0, x1 - x0)
    hx, hy = x1 - 26 * math.cos(a), y1 - 26 * math.sin(a)
    d.line([(x0, y0), (hx, hy)], fill=col, width=w)
    d.polygon([(x1, y1), (hx + 14 * math.cos(a + math.pi / 2), hy + 14 * math.sin(a + math.pi / 2)),
               (hx - 14 * math.cos(a + math.pi / 2), hy - 14 * math.sin(a + math.pi / 2))], fill=col)


def base(pair):
    d = I28 / pair
    return read(d / "none.mp4"), (d / "prompt.txt").read_text().strip(), json.load(open(d / "meta.json"))


def b1():
    rows = []
    for pair, arrs in ARROWS.items():
        v, prompt, meta = base(pair)
        v = v.copy()
        for k in range(12):
            im = Image.fromarray(v[k])
            for a in arrs:
                arrow(im, *a)
            v[k] = np.asarray(im)
        meta.update(arm="r31 B1 arrow on pinned frames", arrows=arrs)
        save("inputs_b1", pair, v, prompt + ARROW_LINE, meta)
        rows.append(v)
        print("b1", pair, flush=True)
    sheet("b1", rows)


def b2():
    import r28
    rows = []
    for pair, shift in (("A_duck_hit", 8), ("A_ball_train", 6)):
        name = pair[2:]
        key, t, prompt = next((k, t, p) for n, k, t, p, _ in r28.ARM_A if n == name)
        with av.open(str(r28.clip_path(key))) as c:
            fr = [x.to_ndarray(format="rgb24", width=960, height=544) for x in c.decode(video=0)]
        t2 = t + shift * 30 / 24
        idx = np.clip(np.round(t2 - 8 * 30 / 24 + np.arange(96) * 30 / 24).astype(int), 0, len(fr) - 1)
        v = np.stack([fr[i] for i in idx])
        meta = json.load(open(I28 / pair / "meta.json"))
        meta.update(arm=f"r31 B2 onset: real window +{shift} frames (contact pinned)", t_src30=t2)
        save("inputs_b2", pair, v, prompt, meta, src=v)
        rows.append(v)
        print("b2", pair, "src frames", idx[0], idx[11], flush=True)
    for pair in ("B_cup_duck", "B_cup_train"):
        none, prompt, meta = base(pair)
        src = read(I28 / pair / "src.mp4")
        sh = 5  # 4 left a gap between the stopped ball and the cup (check_b2, first build)
        none2 = np.concatenate([none[sh:], np.repeat(none[-1:], sh, 0)])
        src2 = np.concatenate([src[sh:], np.repeat(src[-1:], sh, 0)])
        delta = np.abs(none[0].astype(np.int16) - src[0].astype(np.int16)).sum(-1)
        x0, y0, x1, y1 = meta["region"]
        sx, sy = 960 / 1280, 544 / 720
        cx, cy, hw, hh = (x0 + x1) / 2 * sx, (y0 + y1) / 2 * sy, (x1 - x0) * sx * 0.75, (y1 - y0) * sy * 0.75
        box = np.zeros_like(delta, bool)
        box[int(cy - hh):int(cy + hh), int(cx - hw):int(cx + hw)] = True
        m = (delta > 40) & box
        ys, xs = np.nonzero(m)
        piv = (int(xs.max()), int(ys.max()))
        rgba = np.dstack([none[0], (m * 255).astype(np.uint8)])
        cup = Image.fromarray(rgba, "RGBA")
        contact = 8  # new pinned frame where the ball touches the cup (old frame 13); old 14 hides the ball behind the cup
        out = none2.copy()
        for j, ang in zip((9, 10, 11), (5, 10, 15)):
            im = Image.fromarray(src2[contact]).convert("RGBA")
            im.alpha_composite(cup.rotate(-ang, resample=Image.BICUBIC, center=piv))
            out[j] = np.asarray(im.convert("RGB"))
        meta.update(arm="r31 B2 onset: window +5, ball stopped at the cup, cup tipped 5/10/15 deg in pinned frames 9-11", pivot=piv)
        save("inputs_b2", pair, out, prompt, meta, src=src2)
        rows.append(out)
        print("b2", pair, "mask px", int(m.sum()), "pivot", piv, flush=True)
    sheet("b2", rows)


GRIP = {  # pair: (top band height in px at 960x544, edit instruction)
    "A_ball_block_fall": (150, "Remove the blue robotic gripper arm and the orange robotic gripper arm at the top of the image, "
                               "filling that area with the plain grey wall. Keep the brown ball, the red block, the cushion and "
                               "everything else exactly the same."),
    "A_duck_box_fall": (90, "Remove the thin orange robotic gripper fingers at the top of the image, filling that area with the "
                            "plain wall. Keep the yellow rubber duck, the box and everything else exactly the same."),
    "A_stack_release": (140, "Remove the orange robotic gripper at the top of the image, filling that area with the light blue "
                             "wall and the wooden table. Keep the red, yellow and blue blocks and everything else exactly the same."),
}


def b3():
    import torch
    from diffusers import QwenImage21Pipeline
    from PIL import ImageFilter
    pipe = QwenImage21Pipeline.from_pretrained("/path/to/artref/models/Qwen/Qwen-Image-2.1", torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    rows = []
    for pair, (band, ins) in GRIP.items():
        v, prompt, meta = base(pair)
        v = v.copy()
        for k in range(12):
            src = Image.fromarray(v[k])
            ed = pipe(prompt=ins, image=src.resize((1280, 720), Image.BICUBIC), num_inference_steps=40,
                      generator=torch.Generator("cuda").manual_seed(42)).images[0].convert("RGB").resize((960, 544), Image.LANCZOS)
            e = np.asarray(ed).astype(np.int16)
            diff = np.abs(e - v[k].astype(np.int16)).sum(-1) > 45
            diff[band:] = False
            mk = Image.fromarray((diff * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(3))
            a = np.asarray(mk, np.float32)[..., None] / 255
            v[k] = (a * e + (1 - a) * v[k]).round().clip(0, 255).astype(np.uint8)
        p2 = prompt.replace("; an orange gripper is above them", "")
        meta.update(arm="r31 B3 grippers removed from pinned frames", band=band)
        save("inputs_b3", pair, v, p2, meta)
        rows.append(v)
        print("b3", pair, "|", p2, flush=True)
    sheet("b3", rows)


if __name__ == "__main__":
    sys.path.insert(0, str(R / "scripts"))
    {"b1": b1, "b2": b2, "b3": b3}[sys.argv[1]]()
