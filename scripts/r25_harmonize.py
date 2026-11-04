"""Round 25f: make the pasted primitive look like a real object (Qwen-Image-2.1, zero-shot), keeping its place and size.
Per PIQ real19 pair with a box / ball / plank insert: frame t_e of none.mp4 (the real frame + the flat pasted primitive)
goes to Qwen-Image-2.1 with a 'make it real, change nothing else' prompt; only the change inside the insert footprint's
bounding box, dilated 1.6x and feathered, is kept. Out (runs/r25/harm/): {pair}.npz with `delta` (float16 HxWx3, the
edit minus the input frame, zero outside the paste region) and `mask`; {pair}_raw.png (model output), {pair}_in.png,
and check.jpg (input / edit crops, every pair; checked by eye before any H3 run). r25_h3real19.py arm f5 adds `delta`
to every frame >= t_e (static camera; only frames < hold are pinned, so the mover never crosses it there).
Usage: anaconda python r25_harmonize.py --prep (frames), then venv artref312: r25_harmonize.py [--seed 42] [--only pair,pair] [--sheet]"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
INP, OUT = R / "runs/e2e_real_inputs_pf3", R / "runs/r25/harm"
QI = "/path/to/artref/models/Qwen/Qwen-Image-2.1"
KEEP = " Keep it exactly where it is, with the same size, shape and color. Do not change anything else in the picture."
EDIT = {
    "box": "Turn the flat blue square into a real small solid blue wooden cube standing on the table, photographed in this "
           "room: natural light and shading on its faces and a soft contact shadow on the table." + KEEP,
    "ball": "Turn the flat blue disc into a real blue ball resting on the table, photographed in this room: natural light, "
            "shading and highlight, and a soft contact shadow on the table." + KEEP,
    "plank": "Turn the flat magenta line into a real thin magenta wooden stick lying flat on the table, photographed in this "
             "room: natural light and shading and a soft shadow along it on the table." + KEEP,
}


def frame(p, t):
    """frame t of a pair video, from the PNG written by --prep (the Qwen venv has no PyAV)."""
    f = OUT / "frames" / f"{p.parent.name}_{p.stem}.png"
    if not f.exists():
        import av
        with av.open(str(p)) as c:
            for k, fr in enumerate(c.decode(video=0)):
                if k == t:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(fr.to_ndarray(format="rgb24")).save(f)
                    break
    return np.asarray(Image.open(f).convert("RGB"))


def region(none_t, src_t, grow=41, feather=6):
    """Paste region = the insert's footprint grown by `grow` px (room for the shading / contact shadow Qwen adds), feathered.
    The none-vs-src difference also holds the re-rendered mover and codec noise, so only its largest connected
    component (after a 3 px open) is the insert. Also returns a crop box for the check sheet and how many pixels of the
    other components (the mover at t_e) fall inside the region (should be 0)."""
    from scipy import ndimage
    d = np.abs(none_t.astype(np.int16) - src_t.astype(np.int16)).max(-1) > 30
    d = ndimage.binary_opening(d, np.ones((3, 3)))
    lab, n = ndimage.label(d)
    sizes = ndimage.sum(d, lab, range(1, n + 1))
    m = lab == (int(np.argmax(sizes)) + 1)
    g = Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(grow))
    reg = np.asarray(g.filter(ImageFilter.GaussianBlur(feather)), dtype=np.float32) / 255.0
    ys, xs = np.nonzero(reg > 0.01)
    H, W = m.shape
    box = [max(xs.min() - 30, 0), max(ys.min() - 30, 0), min(xs.max() + 30, W), min(ys.max() + 30, H)]
    other = int(((d & ~m) & (reg > 0.01)).sum())
    return reg[..., None], box, other


def sheet():
    tiles = []
    for f in sorted(OUT.glob("*.npz")):
        p = f.stem
        d = np.load(f)
        t = int(json.load(open(INP / p / "meta.json"))["t_e"])
        a = frame(INP / p / "none.mp4", t)
        b = (a.astype(np.float32) + d["delta"].astype(np.float32)).round().clip(0, 255).astype(np.uint8)
        x0, y0, x1, y1 = [int(v) for v in d["box"]]
        cw = 300
        crop = lambda im: Image.fromarray(im[y0:y1, x0:x1]).resize((cw, int(cw * (y1 - y0) / (x1 - x0))))
        A, B = crop(a), crop(b)
        rg = d["mask"].astype(np.float32) > 0.5
        edge = rg & ~np.asarray(Image.fromarray(rg.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(5)), bool)
        c = b.copy(); c[edge] = (255, 0, 0)
        C = crop(c)
        t_ = Image.new("RGB", (cw * 3 + 12, max(A.height, 120) + 18), (40, 40, 40))
        t_.paste(A, (0, 18)); t_.paste(B, (cw + 6, 18)); t_.paste(C, (2 * cw + 12, 18))
        ImageDraw.Draw(t_).text((4, 2), p.replace("piq_", ""), fill=(255, 255, 0))
        tiles.append(t_)
    cols, W = 3, max(t.width for t in tiles)
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    Hs = [max(t.height for t in r) for r in rows]
    S = Image.new("RGB", (W * cols, sum(Hs)), (20, 20, 20))
    y = 0
    for r, h in zip(rows, Hs):
        for k, t in enumerate(r):
            S.paste(t, (k * W, y))
        y += h
    S.save(OUT / "check.jpg", quality=90)
    print("sheet", len(tiles), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default="")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--repaste", action="store_true", help="recompute deltas from the saved raw edits (no GPU)")
    ap.add_argument("--prep", action="store_true", help="only write the t_e frames as PNG (python with PyAV)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.sheet:
        return sheet()
    if a.repaste:
        return repaste()
    man = json.load(open(R / "data/real_eval/manifest.json"))
    kinds = {c["id"]: [iv["type"] for iv in c["interventions"]] for c in (man["clips"] if isinstance(man, dict) else man)}
    pairs = []
    for d in sorted(INP.iterdir()):
        if not d.name.startswith("piq_") or not (d / "none.mp4").exists():
            continue
        cid, k = d.name.rsplit("__", 1)
        if kinds[cid][int(k)] in EDIT and (not a.only or d.name in a.only.split(",")) and not (OUT / f"{d.name}.npz").exists():
            pairs.append((d.name, kinds[cid][int(k)]))
    print("todo", len(pairs), flush=True)
    if a.prep:
        for p, _ in pairs:
            t = int(json.load(open(INP / p / "meta.json"))["t_e"])
            frame(INP / p / "none.mp4", t), frame(INP / p / "src.mp4", t)
        return
    if pairs:
        import torch
        from diffusers import QwenImage21Pipeline
        pipe = QwenImage21Pipeline.from_pretrained(QI, torch_dtype=torch.bfloat16).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        for p, kind in pairs:
            t = int(json.load(open(INP / p / "meta.json"))["t_e"])
            nt, st = frame(INP / p / "none.mp4", t), frame(INP / p / "src.mp4", t)
            Image.fromarray(nt).save(OUT / f"{p}_in.png")
            out = pipe(prompt=EDIT[kind], image=Image.fromarray(nt), num_inference_steps=40,
                       generator=torch.Generator("cuda").manual_seed(a.seed)).images[0]
            out.save(OUT / f"{p}_raw.png")
            paste(p, kind, t, nt, st, out)
    sheet()


def paste(p, kind, t, nt, st, out):
    m, box, other = region(nt, st)
    o = np.asarray(out.convert("RGB").resize((nt.shape[1], nt.shape[0]), Image.LANCZOS), dtype=np.float32)
    delta = m * (o - nt.astype(np.float32))
    np.savez_compressed(OUT / f"{p}.npz", delta=delta.astype(np.float16), mask=m[..., 0].astype(np.float16), box=np.array(box))
    print(p, kind, "t_e", t, "raw", out.size, "region px", int((m > 0.5).sum()), "mover px inside", other, flush=True)


def repaste():
    """Recompute every delta from the saved raw Qwen output with the current region() (no GPU)."""
    for f in sorted(OUT.glob("*_raw.png")):
        p = f.name[:-8]
        t = int(json.load(open(INP / p / "meta.json"))["t_e"])
        paste(p, "-", t, frame(INP / p / "none.mp4", t), frame(INP / p / "src.mp4", t), Image.open(f))
    sheet()


if __name__ == "__main__":
    main()
