"""Round 46: is round 45's insert failure the scenes or the VLM? Pre-registration in RESEARCH.md round 46.
Part 1 (probe): a 2D-only overlap question on the exact PF3 images (8 original frames with the red outline), for the
  round-45 items and the new items; truth = measured overlap of the moving pixels with the outline region.
Part 2 (scenes): 5 clear-depth Physics-IQ center-view clips (CC BY 4.0, data/piq_full), one on-path and one off-path
  insert each; PF2 and PF3 prompts unchanged from round 45 (the variable is the scenes).
  frames (cosmos25):  96-frame windows (round-40 format) -> runs/r46/src/<scene>/{src.npy, src.mp4}, per-frame moving
                      boxes -> runs/r46/src/<scene>/track.json, path sheet runs/r46/paths_<scene>.jpg
  copy  (cosmos25):   runs/r46/edit/<it>/src.npy for every item
  cands (artref312):  round-44i recipe, 4 seeds -> runs/r46/ins/<it>/s<seed>/ + ins/cands_<it>.jpg
  pick IT SEED / write (edit_check.jpg) / pred (PF2, PF3 -> pred.json) / texts (blind sheet)
  probe (cosmos25):   2D probe on round-45 and round-46 items -> runs/r46/probe.json + probe truth
Usage: python r46_run.py frames|copy|cands [IT..]|pick IT SEED|write|pred|texts|probe"""
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
O = R / "runs/r46"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402  (read, KEEP, QI)
import r38_run as R38  # noqa: E402  (WIN, FACT)
import r44i_insert as I44  # noqa: E402  (crop_box, change_mask, hull_mask)
import r45_run as R45  # noqa: E402  (QPF3, outline, ITEMS of round 45)

PIQ = R / "data/piq_full/videos"
# scene: (Physics-IQ name, e = source frame at pinned frame 11, crop (x0, y0, w) in 3840x2160 px)
SCENES = {
 "BN": ("ball-hits-nothing", 88, (0, 150, 2880)),
 "BD": ("ball-hits-duck", 88, (200, 100, 3200)),
 "RF": ("roll-front-box", 84, (0, 0, 3200)),
 "RR": ("rolling-reflection", 90, (800, 600, 2560)),
 "BL": ("block-domino", 88, (0, 120, 3600)),
}
ADD_TABLE = ("Add one small solid wooden block standing on the table inside the red rectangle. It fits inside the "
             "rectangle, its bottom sits flat on the table with a soft contact shadow, and it is lit like the table. Do "
             "not move, remove or change any other object.")
ITEMS = {}  # filled after the frames step (placement on the measured path), see ITEMS_FILE
ITEMS_FILE = O / "items.json"
if ITEMS_FILE.exists():
    ITEMS = json.load(open(ITEMS_FILE))
SEEDS = (42, 7, 11, 23)
HULL = set(ITEMS)  # gate amendment: wooden blocks on light wood -> notched change masks -> convex hull (as r45 I1on, P3)

MOVER45 = {"M1on": "orange", "M1off": "orange", "M2": "grey book", "M3on": "red soda can", "M3mug": "red soda can",
           "I1on": "football", "I2front": "football", "I4on": "red plastic cone", "P3on": "black picture frame",
           "P3off": "black picture frame"}
QPROBE = ("These 8 images are frames from a video filmed by a fixed camera. In every image a thin red outline marks a "
          "fixed region of the picture. Look only at the 2D picture, not at 3D positions. In which of the 8 images does "
          "the {mover} overlap the red outline, meaning some part of the {mover} is drawn on, inside or touching the "
          "outlined region? Answer with the image numbers (1-8) separated by commas, or 'none'. Then one short reason.")


def frames():
    import av
    import r30_inputs as R30
    for sc, (name, e, (x0, y0, w)) in SCENES.items():
        d = O / "src" / sc
        d.mkdir(parents=True, exist_ok=True)
        h = int(round(w * 544 / 960))
        p = next(iter(PIQ.glob(f"*trimmed-{name}.mp4")))
        with av.open(str(p)) as c:
            st = c.streams.video[0]
            fps = float(st.average_rate)
            fr = [np.asarray(f.to_image().crop((x0, y0, x0 + w, y0 + h)).resize((960, 544), Image.BICUBIC))
                  for f in c.decode(video=0)]
        idx = np.clip(np.round(e + (np.arange(96) - 11) * fps / 24).astype(int), 0, len(fr) - 1)
        v = np.stack([fr[i] for i in idx])
        np.save(d / "src.npy", v)
        R30.write(d / "src.mp4", v)
        json.dump({"clip": p.name, "e": e, "crop": [x0, y0, w, h], "fps": fps, "src_idx": idx.tolist(),
                   "licence": "CC BY 4.0, Physics-IQ (Motamed et al. 2025)"}, open(d / "meta.json", "w"))
        # moving pixels per window frame: |frame - median of the window| > 30, eroded, components >= 60 px
        bg = np.median(v[::2].astype(np.float32), 0)
        base = v[11].astype(np.float32).copy()
        tr = {}
        for k in range(96):
            m = moving(v[k], bg)
            if m.sum() < 60:
                continue
            ys, xs = np.nonzero(m)
            tr[k] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), int(m.sum())]
            if k >= 11:
                t = (k - 11) / 84
                base[m] = 0.6 * base[m] + 0.4 * np.array([255 * (1 - t), 60, 255 * t])
        json.dump(tr, open(d / "track.json", "w"))
        im = Image.fromarray(base.clip(0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        for k in list(R38.FACT) + [11, 14, 17, 23, 26, 29]:
            if k in tr:
                b = tr[k][:4]
                dr.rectangle(b, outline=(255, 255, 0) if k in R38.FACT else (0, 255, 0), width=1)
                dr.text((b[0] + 2, b[3] + 2), str(k), fill=(255, 255, 0))
        for x in range(0, 960, 80):
            dr.line([(x, 0), (x, 544)], fill=(0, 200, 200), width=1)
            dr.text((x + 2, 2), str(x), fill=(0, 255, 255))
        for y in range(0, 544, 80):
            dr.line([(0, y), (960, y)], fill=(0, 200, 200), width=1)
            dr.text((2, y + 2), str(y), fill=(0, 255, 255))
        im.save(O / f"paths_{sc}.jpg", quality=88)
        strip = np.concatenate([np.asarray(Image.fromarray(v[k]).resize((240, 136))) for k in [0, 11] + list(R38.FACT[:6])], 1)
        Image.fromarray(strip).save(O / f"strip_{sc}.jpg", quality=85)
        print(sc, name, "fps", fps, "src", idx[0], idx[11], idx[-1], "moving frames", sorted(tr, key=int)[:3], "...",
              flush=True)
    print("frames done")


def moving(f, bg, thr=30):
    d = np.abs(f.astype(np.float32) - bg).mean(2)
    m = np.asarray(Image.fromarray((d > thr).astype(np.uint8) * 255).filter(ImageFilter.MinFilter(3))) > 0
    from scipy import ndimage
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sz = ndimage.sum(m, lab, range(1, n + 1))
    keep = np.isin(lab, [i + 1 for i, s in enumerate(sz) if s >= 60])
    return keep


def copy():
    for it, v in ITEMS.items():
        d = O / "edit" / it
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "src.npy").exists():
            shutil.copy(O / "src" / v["scene"] / "src.npy", d / "src.npy")
    print("copy done")


def cands():
    import torch
    from diffusers import QwenImage21Pipeline
    want = sys.argv[2:] or list(ITEMS)
    pipe = None
    for it in want:
        box, prompt = ITEMS[it]["box"], ITEMS[it]["qwen"]
        v11 = np.load(O / "edit" / it / "src.npy")[11]
        X0, Y0, cw, ch = crop = I44.crop_box(box)
        src = v11[Y0:Y0 + ch, X0:X0 + cw]
        tiles = []
        for s in SEEDS:
            d = O / "ins" / it / f"s{s}"
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "raw.png").exists():
                if pipe is None:
                    pipe = QwenImage21Pipeline.from_pretrained(R37.QI, torch_dtype=torch.bfloat16)
                    pipe.enable_model_cpu_offload()
                    pipe.set_progress_bar_config(disable=True)
                big = Image.fromarray(src).resize((1280, 720), Image.LANCZOS)
                k = 1280 / cw
                ImageDraw.Draw(big).rectangle([(box[0] - X0) * k, (box[1] - Y0) * k, (box[2] - X0) * k, (box[3] - Y0) * k],
                                              outline=(255, 0, 0), width=4)
                pipe(prompt=prompt + R37.KEEP, image=big, num_inference_steps=40,
                     generator=torch.Generator("cpu").manual_seed(s)).images[0].save(d / "raw.png")
            if not (d / "none11.png").exists():
                ed = np.asarray(Image.open(d / "raw.png").convert("RGB").resize((cw, ch), Image.LANCZOS))
                m = I44.change_mask(ed, src, box, crop, hull=it in HULL)
                Image.fromarray((m[..., 0] * 255).astype(np.uint8)).save(d / "mask.png")
                full = v11.astype(np.float32).copy()
                full[Y0:Y0 + ch, X0:X0 + cw] = m * ed + (1 - m) * src
                Image.fromarray(full.round().clip(0, 255).astype(np.uint8)).save(d / "none11.png")
                print("cand", it, s, flush=True)
            n11 = np.asarray(Image.open(d / "none11.png"))
            z = Image.fromarray(n11[Y0:Y0 + ch, X0:X0 + cw]).resize((480, 270))
            z.paste(Image.open(d / "mask.png").convert("RGB").resize((160, 90)), (320, 180))
            t = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(n11).resize((480, 272)))[:270], np.asarray(z)], 1))
            ImageDraw.Draw(t).text((4, 4), f"{it} seed {s}", fill=(255, 255, 0))
            tiles.append(np.asarray(t))
        orig = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v11).resize((480, 270))),
                                               np.asarray(Image.fromarray(src).resize((480, 270)))], 1))
        ImageDraw.Draw(orig).text((4, 4), f"{it} original", fill=(255, 255, 0))
        Image.fromarray(np.concatenate([np.asarray(orig)] + tiles, 0)).save(O / "ins" / f"cands_{it}.jpg", quality=90)
    print("cands done")


def pick():
    it, s = sys.argv[2], int(sys.argv[3])
    box = ITEMS[it]["box"]
    d = O / "edit" / it
    v = np.load(d / "src.npy").astype(np.float32)
    X0, Y0, cw, ch = I44.crop_box(box)
    c = O / "ins" / it / f"s{s}"
    ed = np.asarray(Image.open(c / "raw.png").convert("RGB").resize((cw, ch), Image.LANCZOS), dtype=np.float32)
    m = np.asarray(Image.open(c / "mask.png"), dtype=np.float32)[..., None] / 255.0
    out = v.copy()
    out[:, Y0:Y0 + ch, X0:X0 + cw] = m[None] * ed[None] + (1 - m[None]) * v[:, Y0:Y0 + ch, X0:X0 + cw]
    np.save(d / "none.npy", out.round().clip(0, 255).astype(np.uint8))
    json.dump({"recipe": "r44i", "seed": s, "crop": [X0, Y0, cw, ch]}, open(d / "insert.json", "w"))
    print("pick", it, s)


def added_mask(d):
    """d: edit dir with none.npy and src.npy -> bool (544, 960) changed region of frame 11, holes filled"""
    a, b = np.load(d / "none.npy")[11], np.load(d / "src.npy")[11]
    x = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(2).clip(0, 255).astype(np.uint8)
    m = np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(1.5))) > 24
    k = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))
    pad = Image.new("L", (962, 546), 0)
    pad.paste(k, (1, 1))
    ImageDraw.floodfill(pad, (0, 0), 128)
    m = np.asarray(pad)[1:-1, 1:-1] != 128
    # gate amendment: round-46 blocks are wood on light wood -> fragmented change region -> convex hull (as r45 P3off)
    return I44.hull_mask(m) if d.parent.parent == O else m


def write():
    import r36_inputs as I
    tiles = []
    for it, v in ITEMS.items():
        d = O / "edit" / it
        none, s = np.load(d / "none.npy"), np.load(d / "src.npy")
        I.write(d / "none.mp4", none)
        m = added_mask(d)
        ys, xs = np.nonzero(m)
        bx = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else [0, 0, 960, 544]
        cr = (max(0, bx[0] - 120), max(0, bx[1] - 80), min(960, bx[2] + 120), min(544, bx[3] + 80))
        ks = v["kstar"]
        t = Image.fromarray(np.concatenate([
            np.asarray(Image.fromarray(s[11]).resize((480, 272))), np.asarray(Image.fromarray(none[11]).resize((480, 272))),
            np.asarray(Image.fromarray(none[11]).crop(cr).resize((480, 272))),
            np.asarray(Image.fromarray(R45.outline(s[ks], m)).crop(cr).resize((480, 272)))], 1))
        ImageDraw.Draw(t).text((4, 4), f"{it} {v['side']}-path; last tile = ORIGINAL frame {ks} with the added outline",
                               fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    Image.fromarray(np.concatenate(tiles, 0)).save(O / "edit_check.jpg", quality=85)
    print("write done")


def pred():
    import r31_predict as P
    import r41_run as R41
    vlm = P.VLM("qwen35")
    f = O / "pred.json"
    out = json.load(open(f)) if f.exists() else {}
    sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
    for it, v in ITEMS.items():
        o = out.setdefault(it, {})
        if "PF2" in o and "PF3" in o:
            continue
        ed, fv = R37.read(O / "edit" / it / "none.mp4"), np.load(O / "edit" / it / "src.npy")
        win = [sz(ed[j]) for j in R38.WIN]
        fact = [fv[min(j, len(fv) - 1)] for j in R38.FACT]
        if "PF2" not in o:
            o["PF2"] = vlm.ask(win + [sz(a) for a in fact], R41.QPF2.format(scene=v["state"], edit=v["words"]), max_new=600)
        if "PF3" not in o:
            m = added_mask(O / "edit" / it)
            ol = [R45.outline(a, m) for a in fact]
            Image.fromarray(np.concatenate([np.asarray(sz(a).resize((320, 180))) for a in ol], 1)).save(
                O / "edit" / it / "pf3_fact.jpg", quality=85)
            o["PF3"] = vlm.ask(win + [sz(a) for a in ol], R45.QPF3.format(scene=v["state"], edit=v["words"]), max_new=700)
        json.dump(out, open(f, "w"), indent=1)
        print(it, json.dumps(o)[:500], flush=True)
    print("pred done")


def texts():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    rng = random.Random(46)
    key, lines = {}, ["# Round 46 blind text sheet: label each prediction ok / partial / no against the expected outcome", ""]
    for it, v in ITEMS.items():
        arms = ["PF2", "PF3"]
        rng.shuffle(arms)
        key[it] = {"X": arms[0], "Y": arms[1]}
        lines += [f"## {it}", f"expected: {v['O']}", f"- X: {C.clean(pr[it][arms[0]])}", f"- Y: {C.clean(pr[it][arms[1]])}", ""]
    (O / "texts_blind.md").write_text("\n".join(lines))
    json.dump(key, open(O / "texts_key.json", "w"), indent=1)
    print("texts done")


def probe_items():
    """(tag, edit dir, mover name) for the round-45 and round-46 items"""
    out = [(f"r45/{it}", R / "runs/r45/edit" / it, MOVER45[it], it == "P3off") for it in R45.ITEMS]
    out += [(f"r46/{it}", O / "edit" / it, v["mover"], False) for it, v in ITEMS.items()]
    return out


def probe():
    """2D-only overlap probe on the exact PF3 images. Truth per FACT frame: moving pixels (|frame - window median| > 30,
    components >= 60 px) inside the outlined region (the added mask dilated by the 3 px outline ring) >= 20 px."""
    import r31_predict as P
    f = O / "probe.json"
    out = json.load(open(f)) if f.exists() else {}
    sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
    vlm = None
    for tag, d, mover, hull in probe_items():
        if not (d / "none.npy").exists():
            continue  # round-46 edit not picked yet
        fv = np.load(d / "src.npy")
        m = added_mask(d)
        if hull:
            m = I44.hull_mask(m)
        reg = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))) > 0
        bg = np.median(fv[::2].astype(np.float32), 0)
        fact = [fv[min(j, len(fv) - 1)] for j in R38.FACT]
        truth = [int((moving(a, bg) & reg).sum()) for a in fact]
        o = out.setdefault(tag, {})
        o["truth_px"] = truth
        o["truth"] = [i + 1 for i, t in enumerate(truth) if t >= 20]
        if "answer" not in o:
            if vlm is None:
                vlm = P.VLM("qwen35")
            ol = [R45.outline(a, m) for a in fact]
            o["answer"] = vlm.ask([sz(a) for a in ol], QPROBE.format(mover=mover), max_new=200)
        json.dump(out, open(f, "w"), indent=1)
        print(tag, "truth", o["truth"], "px", truth, "|", o["answer"][:200].replace("\n", " "), flush=True)
    print("probe done")


if __name__ == "__main__":
    {"frames": frames, "copy": copy, "cands": cands, "pick": pick, "write": write, "pred": pred, "texts": texts,
     "probe": probe}[sys.argv[1]]()
