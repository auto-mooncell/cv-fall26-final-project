"""Round 48: does the measured-contact layer (round 47) carry over to other inserted objects? Pre-registration in
RESEARCH.md round 48. Same scenes / paths as rounds 45-47; the variable is the inserted object type:
ball (gets knocked away), topple (light tall object, gets knocked over), soft (cushion / towel, absorbs).
  copy  (any):        runs/r48/edit/<it>/src.npy from the round-45 / 46 source windows
  cands (artref312):  round-44i recipe (crop edit + change mask, hull), 4 seeds -> runs/r48/ins/<it>/s<seed>/
  pick IT SEED / write (edit_check.jpg)
  contact (cosmos25): round-47 contact module, unchanged -> runs/r48/contact.json
  pred (cosmos25):    PF4 (round-47 prompt and facts, unchanged) -> runs/r48/pred.json
  texts (no GPU):     text sheet PF4 vs expected -> runs/r48/texts.md
  inputs (no GPU):    runs/r48/inputs_{S,PF4,O}/<it>
Usage: python r48_run.py copy|cands [IT..]|pick IT SEED|write|contact|pred|texts|inputs"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
O = R / "runs/r48"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402  (read, KEEP, QI)
import r38_run as R38  # noqa: E402  (WIN, FACT)
import r44i_insert as I44  # noqa: E402  (crop_box, change_mask, hull_mask)
import r45_run as R45  # noqa: E402  (outline)
import r46_run as R46  # noqa: E402  (moving)
import r47_run as R47  # noqa: E402  (blobs, QPF4, FACT_YES, FACT_NO)

ITEMS = json.load(open(O / "items.json"))
SEEDS = (42, 7, 11, 23)


def copy():
    for it, v in ITEMS.items():
        d = O / "edit" / it
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "src.npy").exists():
            shutil.copy(R / v["src"] / "src.npy", d / "src.npy")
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
                m = I44.change_mask(ed, src, box, crop, hull=True)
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
    """changed region of frame 11, holes filled, convex hull (all round-48 items)"""
    a, b = np.load(d / "none.npy")[11], np.load(d / "src.npy")[11]
    x = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(2).clip(0, 255).astype(np.uint8)
    m = np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(1.5))) > 24
    k = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))
    pad = Image.new("L", (962, 546), 0)
    pad.paste(k, (1, 1))
    ImageDraw.floodfill(pad, (0, 0), 128)
    return I44.hull_mask(np.asarray(pad)[1:-1, 1:-1] != 128)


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
        ImageDraw.Draw(t).text((4, 4), f"{it} {v['type']} {v['side']}-path; last tile = ORIGINAL frame {ks} + outline",
                               fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    for j in range(0, len(tiles), 7):
        Image.fromarray(np.concatenate(tiles[j:j + 7], 0)).save(O / f"edit_check_{j // 7}.jpg", quality=85)
    print("write done")


def contact():
    """round-47 contact rule, unchanged (see r47_run docstring)"""
    res, tiles = {}, []
    for it, v in ITEMS.items():
        d = O / "edit" / it
        fv = np.load(d / "src.npy")
        m = added_mask(d)
        reg = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))) > 0
        ys, xs = np.nonzero(m)
        y_add = int(ys.max())
        bg = np.median(fv[::2].astype(np.float32), 0)
        prev, rows, hit = None, [], None
        for k in range(12, 96):
            b, ov = R47.blobs(R46.moving(fv[k], bg), reg)
            if ov < 20:
                prev = None
                continue
            by, bx = np.nonzero(b)
            bot, xc, h = int(by.max()), float(bx.mean()), int(by.max() - by.min() + 1)
            falling = prev is not None and (bot - prev[0]) > max(4, abs(xc - prev[1]))
            near = abs(bot - y_add) <= max(8, 0.3 * h)
            rows.append([k, ov, bot, round(xc, 1), h, bool(falling), bool(near)])
            if hit is None and not falling and near:
                hit = k
            prev = (bot, xc)
        res[it] = {"side": v["side"], "type": v["type"], "y_add": y_add, "contact": hit is not None, "k": hit,
                   "t_s": None if hit is None else round((hit - 11) / 24, 2), "frames": rows}
        ok = (hit is not None) == (v["side"] == "on")
        print(it, v["side"], "contact", hit is not None, "k", hit, "y_add", y_add, "OK" if ok else "WRONG",
              "| overlap frames", [(r[0], r[2], r[5], r[6]) for r in rows][:8], flush=True)
        k = hit if hit is not None else (rows[0][0] if rows else v["kstar"])
        f = R45.outline(fv[k], m)
        cr = (max(0, xs.min() - 140), max(0, ys.min() - 90), min(960, xs.max() + 140), min(544, ys.max() + 90))
        t = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(np.load(d / "none.npy")[11]).resize((480, 272))),
                                            np.asarray(Image.fromarray(f).crop(cr).resize((480, 272)))], 1))
        ImageDraw.Draw(t).text((4, 4), f"{it} {v['side']}: contact={hit is not None} k={k} {'OK' if ok else 'WRONG'}",
                               fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    json.dump(res, open(O / "contact.json", "w"), indent=1)
    for j in range(0, len(tiles), 7):
        Image.fromarray(np.concatenate(tiles[j:j + 7], 0)).save(O / f"contact_{j // 7}.jpg", quality=85)
    n = sum(r["contact"] == (r["side"] == "on") for r in res.values())
    print("contact module right on", n, "/", len(res))


def pred():
    import r31_predict as P
    vlm = P.VLM("qwen35")
    ct = json.load(open(O / "contact.json"))
    f = O / "pred.json"
    out = json.load(open(f)) if f.exists() else {}
    sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
    for it, v in ITEMS.items():
        if "PF4" in out.get(it, {}):
            continue
        c = ct[it]
        fact = (R47.FACT_YES.format(mover=v["mover"], t=max(c["t_s"], 0.1)) if c["contact"]
                else R47.FACT_NO.format(mover=v["mover"]))
        d = O / "edit" / it
        ed, fv = R37.read(d / "none.mp4"), np.load(d / "src.npy")
        win = [sz(ed[j]) for j in R38.WIN]
        fact_fr = [sz(fv[min(j, len(fv) - 1)]) for j in R38.FACT]
        out[it] = {"fact": fact, "PF4": vlm.ask(win + fact_fr, R47.QPF4.format(scene=v["state"], edit=v["words"],
                                                                                fact=fact), max_new=600)}
        json.dump(out, open(f, "w"), indent=1)
        print(it, json.dumps(out[it])[:400], flush=True)
    print("pred done")


def texts():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    lines = ["# Round 48 text sheet: label PF4 ok / partial / no against the expected outcome (round-48 text rule)", ""]
    for it, v in ITEMS.items():
        lines += [f"## {it} ({v['type']}, {v['side']}-path)", f"expected: {v['O']}", f"- PF4: {C.clean(pr[it]['PF4'])}", ""]
    (O / "texts.md").write_text("\n".join(lines))
    print("texts done")


def inputs():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    for arm in ("S", "PF4", "O"):
        for it, v in ITEMS.items():
            d = O / f"inputs_{arm}" / it
            d.mkdir(parents=True, exist_ok=True)
            for fn, p in (("none.mp4", O / "edit" / it / "none.mp4"), ("src.mp4", R / v["src_mp4"])):
                if not (d / fn).exists():
                    os.symlink(p.resolve(), d / fn)
            tail = {"S": "", "PF4": " " + C.clean(pr[it]["PF4"]), "O": " " + v["O"]}[arm]
            (d / "prompt.txt").write_text(v["state"] + tail)
            json.dump({"pair": it, "t_e": 8, "frames": 96, "arm": f"r48 {arm}", "kind": f"insert-{v['type']}-{v['side']}"},
                      open(d / "meta.json", "w"))
    print("inputs done")


if __name__ == "__main__":
    {"copy": copy, "cands": cands, "pick": pick, "write": write, "contact": contact, "pred": pred, "texts": texts,
     "inputs": inputs}[sys.argv[1]]()
