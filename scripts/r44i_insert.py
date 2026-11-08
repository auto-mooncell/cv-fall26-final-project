"""Round 44i: a better insert edit (the added objects do not blend into the frame).
What was wrong with the round-37..44 insert edit (runs/r44/insert_zoom.jpg): Qwen draws the object larger than / outside
the box and redraws the whole frame (mean abs change outside the box 13-29 / 765), and the fixed 1.3x box paste then
cuts the object (I2 crate ends became half-transparent ghosts, P3 neighbour box cut in half); blocks were placed in
front of a board instead of on it (M2, I4).
New recipe, edit construction only (outcome texts, windows and arms unchanged):
  1. edit a 16:9 crop around the box (3x the box, at least 320 px wide) upscaled to 1280x720, red box drawn as before;
  2. prompt says what the object rests on, that it fits in the box, with a soft contact shadow, lit like the scene;
  3. paste mask = where the edit actually changed the crop (|edit - src| > 24, components touching the 1.5x box,
     dilated 4 px, feathered 3 px) -> object + its shadow, nothing else;
  4. seeds 42 / 7 / 11 / 23; I pick one per item by look only (object identity, rests on its support, scale, shadow,
     no seam), and the user sees the candidates.
  cands (artref312): runs/r44/ins/<it>/s<seed>/{raw.png, none11.png, mask.png} + sheet runs/r44/ins/cands_<it>.jpg
  pick IT SEED (cosmos25): runs/r44/edit/<it>/none.npy from that candidate (old edit kept in edit/<it>/v1/)
Usage: python r44i_insert.py cands [IT ..] | pick IT SEED"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
O = R / "runs/r44"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402  (QI, KEEP)
import r44_run as R44  # noqa: E402  (ITEMS)

SEEDS = (42, 7, 11, 23)
# items whose object is coloured like its support (cardboard on wood): the change mask misses faces of the object, so
# the mask is the convex hull of the changed component (the object's outline), pasted solid
HULL = {"P3"}


def hull_mask(b):
    """b: bool (h, w) -> bool convex hull (monotone chain over the boundary pixels)"""
    ys, xs = np.nonzero(b)
    if len(xs) < 3:
        return b
    pts = sorted(set(zip(xs.tolist(), ys.tolist())))

    def cross(o, a, c):
        return (a[0] - o[0]) * (c[1] - o[1]) - (a[1] - o[1]) * (c[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    im = Image.new("L", (b.shape[1], b.shape[0]), 0)
    ImageDraw.Draw(im).polygon(lo[:-1] + up[:-1], fill=255)
    return np.asarray(im) > 0
PROMPT = {
 "P3": "Add one closed brown cardboard box standing flat on the wooden floor inside the red rectangle. It fits inside the rectangle, sits on the floor with a soft contact shadow and is lit like the rest of the floor. Do not move, remove or change any other object.",
 "M1": "Add one small solid wooden block resting on the sloping wooden ramp inside the red rectangle. Its bottom sits flat on the ramp surface, it fits inside the rectangle, casts a soft contact shadow on the ramp and is lit like the ramp. Do not change anything else.",
 "M2": "Add one small solid wooden block resting on top of the thin sloping wooden board inside the red rectangle. The board is under the block and holds it up; the block's bottom face touches the top edge of the board. It fits inside the rectangle and is lit like the board. Do not change anything else.",
 "I2": "Add one heavy wooden box standing on the carpet inside the red rectangle, between the football and the pyramid of cones. It fits inside the rectangle, stands on the carpet with a soft contact shadow and matches the room's lighting. Do not move or change the football, the cones or anything else.",
}


def crop_box(box):
    x0, y0, x1, y1 = box
    cw = max(3 * (x1 - x0), 3 * (y1 - y0) * 16 / 9, 320)
    cw = min(cw, 960)
    ch = cw * 9 / 16
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0 = int(round(min(max(0, cx - cw / 2), 960 - cw)))
    Y0 = int(round(min(max(0, cy - ch / 2), 544 - ch)))
    return X0, Y0, int(round(cw)), int(round(ch))


def change_mask(ed, src, box, crop, hull=False):
    """ed, src: crop arrays (h, w, 3) uint8; box in frame coords -> float mask (h, w, 1) of the changed object"""
    X0, Y0, cw, ch = crop
    d = np.abs(ed.astype(np.int16) - src.astype(np.int16)).mean(2)
    d = np.asarray(Image.fromarray(d.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)))
    m = d > 24
    # keep the changed pixels connected to the (1.5x) box: flood from the box by repeated dilation inside m
    x0, y0, x1, y1 = box
    w, h = (x1 - x0) * 0.25, (y1 - y0) * 0.25
    seed = np.zeros_like(m)
    seed[max(0, int(y0 - h - Y0)):int(y1 + h - Y0), max(0, int(x0 - w - X0)):int(x1 + w - X0)] = True
    keep = seed & m
    for _ in range(200):
        g = keep | (np.roll(keep, 1, 0) | np.roll(keep, -1, 0) | np.roll(keep, 1, 1) | np.roll(keep, -1, 1))
        g &= m
        if (g == keep).all():
            break
        keep = g
    # close small gaps, then fill enclosed holes (object parts coloured like the background: cardboard on wood)
    k = Image.fromarray((keep * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))
    pad = Image.new("L", (k.width + 2, k.height + 2), 0)
    pad.paste(k, (1, 1))
    ImageDraw.floodfill(pad, (0, 0), 128)
    filled = np.asarray(pad)[1:-1, 1:-1] != 128
    if hull:
        filled = hull_mask(filled)
    mi = Image.fromarray((filled * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(3))
    return np.asarray(mi, dtype=np.float32)[..., None] / 255.0


def cands():
    import torch
    from diffusers import QwenImage21Pipeline
    want = sys.argv[2:] or list(PROMPT)
    pipe = None
    for it in want:
        box = R44.ITEMS[it][1]
        v11 = np.load(O / "edit" / it / "src.npy")[11]
        X0, Y0, cw, ch = crop = crop_box(box)
        src = v11[Y0:Y0 + ch, X0:X0 + cw]
        tiles = []
        for s in SEEDS:
            d = O / "ins" / it / f"s{s}"
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "none11.png").exists() and (d / "raw.png").exists():
                out = Image.open(d / "raw.png")  # recomposite only (mask change), no new edit
            elif not (d / "none11.png").exists():
                if pipe is None:
                    pipe = QwenImage21Pipeline.from_pretrained(R37.QI, torch_dtype=torch.bfloat16)
                    pipe.enable_model_cpu_offload()
                    pipe.set_progress_bar_config(disable=True)
                big = Image.fromarray(src).resize((1280, 720), Image.LANCZOS)
                k = 1280 / cw
                ImageDraw.Draw(big).rectangle([(box[0] - X0) * k, (box[1] - Y0) * k, (box[2] - X0) * k, (box[3] - Y0) * k],
                                              outline=(255, 0, 0), width=4)
                out = pipe(prompt=PROMPT[it] + R37.KEEP, image=big, num_inference_steps=40,
                           generator=torch.Generator("cpu").manual_seed(s)).images[0]
                out.save(d / "raw.png")
            if not (d / "none11.png").exists():
                ed = np.asarray(out.convert("RGB").resize((cw, ch), Image.LANCZOS))
                m = change_mask(ed, src, box, crop, hull=it in HULL)
                Image.fromarray((m[..., 0] * 255).astype(np.uint8)).save(d / "mask.png")
                full = v11.astype(np.float32).copy()
                full[Y0:Y0 + ch, X0:X0 + cw] = m * ed + (1 - m) * src
                Image.fromarray(full.round().clip(0, 255).astype(np.uint8)).save(d / "none11.png")
                print("cand", it, s, "mask px", int((m > 0.5).sum()), flush=True)
            n11 = np.asarray(Image.open(d / "none11.png"))
            m = np.asarray(Image.open(d / "mask.png"))
            z = Image.fromarray(n11[Y0:Y0 + ch, X0:X0 + cw]).resize((480, 270))
            mz = Image.fromarray(m).convert("RGB").resize((160, 90))
            z.paste(mz, (320, 180))
            f = Image.fromarray(n11).resize((480, 272))
            t = Image.fromarray(np.concatenate([np.asarray(f)[:270], np.asarray(z)], 1))
            ImageDraw.Draw(t).text((4, 4), f"{it} seed {s}", fill=(255, 255, 0))
            tiles.append(np.asarray(t))
        orig = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v11).resize((480, 270))),
                                               np.asarray(Image.fromarray(src).resize((480, 270)))], 1))
        ImageDraw.Draw(orig).text((4, 4), f"{it} original", fill=(255, 255, 0))
        Image.fromarray(np.concatenate([np.asarray(orig)] + tiles, 0)).save(O / "ins" / f"cands_{it}.jpg", quality=90)
    print("cands done")


def pick():
    it, s = sys.argv[2], int(sys.argv[3])
    box = R44.ITEMS[it][1]
    d = O / "edit" / it
    (d / "v1").mkdir(exist_ok=True)
    for f in ("none.npy", "none.mp4", "edit_raw.png"):
        if (d / f).exists() and not (d / "v1" / f).exists():
            shutil.move(str(d / f), str(d / "v1" / f))
    v = np.load(d / "src.npy").astype(np.float32)
    X0, Y0, cw, ch = crop_box(box)
    c = O / "ins" / it / f"s{s}"
    ed = np.asarray(Image.open(c / "raw.png").convert("RGB").resize((cw, ch), Image.LANCZOS), dtype=np.float32)
    m = np.asarray(Image.open(c / "mask.png"), dtype=np.float32)[..., None] / 255.0
    out = v.copy()
    out[:, Y0:Y0 + ch, X0:X0 + cw] = m[None] * ed[None] + (1 - m[None]) * v[:, Y0:Y0 + ch, X0:X0 + cw]
    np.save(d / "none.npy", out.round().clip(0, 255).astype(np.uint8))
    json.dump({"recipe": "r44i", "seed": s, "crop": [X0, Y0, cw, ch]}, open(d / "insert_v2.json", "w"))
    print("pick", it, s)


if __name__ == "__main__":
    {"cands": cands, "pick": pick}[sys.argv[1]]()
