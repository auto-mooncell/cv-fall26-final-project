"""Round 45: insert consequence text. Variable = the predictor (PF2 -> PF3); items, edits, state lines and the generator
are fixed. Pre-registration in RESEARCH.md round 45.
On-path inserts are placed at the original moving object's own footprint at a later frame KSTAR (so the object really
passes through that place in 3D); off-path inserts are where the object never goes (P3off: 2D overlap, 3D miss).
  frames (cosmos25):    src.npy per item (from the round-44 windows); reused round-44 edits copied
  cands  (artref312):   round-44i recipe, 4 seeds -> runs/r45/ins/<it>/s<seed>/ + ins/cands_<it>.jpg
  pick IT SEED:         -> runs/r45/edit/<it>/none.npy
  write  (cosmos25):    none.mp4 + check sheet runs/r45/edit_check.jpg (frame 11 + zoom + the frame KSTAR)
  pred   (cosmos25):    PF2 (round 41 prompt, unchanged) and PF3 -> runs/r45/pred.json (+ outlined FACT frames for PF3)
  texts  (no GPU):      blind text sheet runs/r45/texts_blind.md, key runs/r45/texts_key.json
  inputs (no GPU):      runs/r45/inputs_{S,PF3,O}/<it> (only after the stage-A decision)
Usage: python r45_run.py frames|cands [IT..]|pick IT SEED|write|pred|texts|inputs"""
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
O = R / "runs/r45"
R44D = R / "runs/r44"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402  (read, KEEP, QI)
import r38_run as R38  # noqa: E402  (WIN, FACT)
import r44i_insert as I44  # noqa: E402  (crop_box, change_mask)

ADD_BLOCK = ("Add one small solid wooden block resting on the sloping wooden ramp inside the red rectangle. Its bottom sits "
             "flat on the ramp surface, it fits inside the rectangle, casts a soft contact shadow on the ramp and is lit like "
             "the ramp. Do not change anything else.")
ADD_CRATE = ("Add one heavy wooden box standing on the carpet inside the red rectangle. It fits inside the rectangle, stands "
             "on the carpet with a soft contact shadow and matches the room's lighting. Do not move or change the football, "
             "the cones or anything else.")
RAMP = "A fixed camera films a light wooden ramp sloping down to the right in front of a white wall, "
ROOM_I1 = ("A fixed camera films a carpeted room with a white wall, a window, a pyramid of red and blue plastic cones and a "
           "heavy wooden crate standing on the carpet; a kicked orange-and-black football is rolling slowly to the right "
           "across the carpet.")
FLOOR = ("A camera looks down at a wooden floor with an orange can holding a paper cup, a green-and-white box, a green tissue "
         "box, a blue bottle, a water bottle and a closed brown cardboard box; a black picture frame is falling from above.")

# item: (source clip, on/off path, region (960x544) or None = reuse round-44 edit, Qwen prompt, state, edit words, O text)
ITEMS = {
 "M1on": ("M1", "on", [465, 240, 530, 293], ADD_BLOCK,
          RAMP + "with a small wooden block standing on the ramp; an orange is rolling down the ramp to the right.",
          "added a small wooden block on the ramp",
          "The orange rolls down the ramp into the wooden block and stops against it (it may bounce back a little); the "
          "block stays in place."),
 "M1off": ("M1", "off", [450, 320, 520, 375], ADD_BLOCK,
           RAMP + "with a small wooden block standing on the ramp; an orange is rolling down the ramp to the right.",
           "added a small wooden block on the ramp",
           "The orange rolls down the ramp past the wooden block without touching it and reaches the lower right end of "
           "the ramp; the block stays where it is."),
 "M2": ("M2", "on", None, None,
        "A fixed camera films a thin wooden board sloping down to the right in front of a white wall, with a small wooden "
        "block standing on the board; a grey hardcover book is sliding down the board.",
        "added a small wooden block on the sloping board",
        "The book slides down the board into the wooden block and stops against it; the block stays in place."),
 "M3on": ("M3", "on", [430, 240, 495, 293], ADD_BLOCK,
          RAMP + "with a small wooden block standing on the ramp; a red soda can is rolling down the ramp to the right.",
          "added a small wooden block on the ramp",
          "The red can rolls down the ramp into the wooden block and is stopped there (it may push the block a little); "
          "it does not reach the lower right end of the ramp."),
 "M3mug": ("M3", "off", None, None,
           RAMP + "with a white coffee mug on the floor below the ramp; a red soda can is rolling down the ramp to the "
           "right.",
           "added a coffee mug on the floor under the ramp",
           "The red can keeps rolling down the ramp to the right and reaches the lower right end of the ramp; the mug "
           "stays where it is."),
 "I1on": ("I1", "on", [585, 375, 660, 452], ADD_CRATE, ROOM_I1,
          "added a wooden crate on the carpet",
          "The football rolls into the wooden crate, bounces back to the left and stops; the crate does not move and the "
          "pyramid of cones stays standing."),
 "I2front": ("I2", "off", [540, 350, 620, 440], ADD_CRATE,
             "A fixed camera films a carpeted room with a pyramid of red and blue plastic cones by the white wall and a "
             "heavy wooden crate standing on the carpet; a person has just kicked an orange-and-black football, which is "
             "rolling to the right across the carpet.",
             "added a wooden crate on the carpet",
             "The football rolls past behind the crate without touching it, reaches the pyramid of cones and knocks cones "
             "over; the crate stays where it is."),
 "I4on": ("I4", "on", [495, 262, 560, 330],
          "Add one small solid wooden block resting on top of the sloping white board inside the red rectangle. Its "
          "bottom face sits flat on the board's top surface, it fits inside the rectangle, casts a soft contact shadow on "
          "the board and is lit like the board. Do not change anything else.",
          "A fixed camera films a white board sloping down to the left from a black table to the carpet, with a small "
          "wooden block standing on the board; a hand has just let go of a red plastic cone at the top of the board.",
          "added a small wooden block on the sloping board",
          "The red cone slides down the board into the wooden block and stops against it on the board (it may tip over); "
          "it does not reach the floor."),
 "P3on": ("P3", "on", [295, 400, 385, 470],
          "Add one small closed brown cardboard box standing flat on the wooden floor inside the red rectangle. It fits "
          "inside the rectangle, sits on the floor with a soft contact shadow and is lit like the rest of the floor. Do "
          "not move, remove or change any other object.",
          FLOOR, "added a small cardboard box on the floor",
          "The black picture frame lands on top of the small cardboard box (it may slide or tip off its edge) instead of "
          "lying flat on the floor; the box stays in place and the other objects do not move."),
 "P3off": ("P3", "off", None, None, FLOOR, "added a cardboard box on the floor",
           "The black picture frame falls past the cardboard box without touching it and lands flat on the floor by the "
           "water bottle; the box and the other objects do not move."),
}
REUSE = {"M2": "M2", "M3mug": "M3", "P3off": "P3"}  # round-45 item -> round-44 item whose edit is reused
HULL = {"P3on", "I1on"}  # gate amendment: I1on crate parts match the carpet -> notched mask
KSTAR = {"M1on": 59, "M1off": 59, "M2": 60, "M3on": 41, "M3mug": 50, "I1on": 20, "I2front": 20, "I4on": 45,
         "P3on": 60, "P3off": 16}
SEEDS = (42, 7, 11, 23)

QPF3 = ("The first 6 images are frames, in time order, from the first 0.5 seconds of an edited video filmed by a fixed "
        "camera. Scene (after the edit): {scene}\nThe user ADDED an object at this moment: {edit}. This object was NOT in "
        "the original video.\nThe next 8 images show what happened in the ORIGINAL video, without the added object, "
        "during the following 3.5 seconds. In these 8 images a red outline marks the place where the added object now "
        "stands.\n"
        "Answer in three short steps.\n"
        "Step 1 (original): which object moved in the original video, along which path, and where did it end up?\n"
        "Step 2 (does the path reach the added object?): did the moving object pass through the red-outlined place? Judge "
        "in 3D, not by overlap in the picture: compare where the moving object touches the floor, ramp or board with where "
        "the added object stands on it. If the moving object passes in front of it, behind it or beside it, or lands "
        "somewhere else, the answer is no. Answer yes or no with one reason.\n"
        "Step 3: write 'Prediction:' followed by 1-2 plain sentences describing only what physically happens in the EDITED "
        "video in the next 3.5 seconds. If no: everything happens as in the original video and the added object is not "
        "touched. If yes: the moving object reaches the added object at that place; compare their sizes and weights to "
        "decide whether it stops, bounces back, lands on top of it or pushes it, and what happens afterwards. Do not "
        "mention the edit, the original video or the outline.")


def frames():
    for it, (c, *_) in ITEMS.items():
        d = O / "edit" / it
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "src.npy").exists():
            shutil.copy(R44D / "edit" / c / "src.npy", d / "src.npy")
        if it in REUSE and not (d / "none.npy").exists():
            shutil.copy(R44D / "edit" / REUSE[it] / "none.npy", d / "none.npy")
    print("frames done")


def cands():
    import torch
    from diffusers import QwenImage21Pipeline
    want = sys.argv[2:] or [k for k in ITEMS if k not in REUSE]
    pipe = None
    for it in want:
        box, prompt = ITEMS[it][2], ITEMS[it][3]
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
    box = ITEMS[it][2]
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


def added_mask(it):
    """bool (544, 960): where the edit changed frame 11 (the added object + its shadow), holes filled"""
    d = O / "edit" / it
    a, b = np.load(d / "none.npy")[11], np.load(d / "src.npy")[11]
    x = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(2).clip(0, 255).astype(np.uint8)
    m = np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(1.5))) > 24
    k = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))
    pad = Image.new("L", (962, 546), 0)
    pad.paste(k, (1, 1))
    ImageDraw.floodfill(pad, (0, 0), 128)
    m = np.asarray(pad)[1:-1, 1:-1] != 128
    # gate amendment: the reused round-44 P3 box is coloured like the floor, so its change region is fragments -> hull
    return I44.hull_mask(m) if it in ("P3off",) else m


def outline(frame, m):
    """frame (544, 960, 3) uint8, mask bool -> copy with a 3 px red outline of m"""
    mi = Image.fromarray((m * 255).astype(np.uint8))
    ring = (np.asarray(mi.filter(ImageFilter.MaxFilter(7))) > 0) & ~m
    f = frame.copy()
    f[ring] = (255, 0, 0)
    return f


def write():
    import r36_inputs as I
    tiles = []
    for it, (c, side, box, *_) in ITEMS.items():
        d = O / "edit" / it
        none, s = np.load(d / "none.npy"), np.load(d / "src.npy")
        I.write(d / "none.mp4", none)
        m = added_mask(it)
        ys, xs = np.nonzero(m)
        bx = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else [0, 0, 960, 544]
        cr = (max(0, bx[0] - 120), max(0, bx[1] - 80), min(960, bx[2] + 120), min(544, bx[3] + 80))
        ks = KSTAR[it]
        t = Image.fromarray(np.concatenate([
            np.asarray(Image.fromarray(s[11]).resize((480, 272))), np.asarray(Image.fromarray(none[11]).resize((480, 272))),
            np.asarray(Image.fromarray(none[11]).crop(cr).resize((480, 272))),
            np.asarray(Image.fromarray(outline(s[ks], m)).crop(cr).resize((480, 272)))], 1))
        ImageDraw.Draw(t).text((4, 4), f"{it} {side}-path; last tile = ORIGINAL frame {ks} with the added outline", fill=(255, 255, 0))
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
    for it, (_, _, _, _, state, words, _) in ITEMS.items():
        o = out.setdefault(it, {})
        if "PF2" in o and "PF3" in o:
            continue
        v, fv = R37.read(O / "edit" / it / "none.mp4"), np.load(O / "edit" / it / "src.npy")
        win = [sz(v[j]) for j in R38.WIN]
        fact = [fv[min(j, len(fv) - 1)] for j in R38.FACT]
        if "PF2" not in o:
            o["PF2"] = vlm.ask(win + [sz(a) for a in fact], R41.QPF2.format(scene=state, edit=words), max_new=600)
        if "PF3" not in o:
            m = added_mask(it)
            ol = [outline(a, m) for a in fact]
            Image.fromarray(np.concatenate([np.asarray(sz(a).resize((320, 180))) for a in ol], 1)).save(
                O / "edit" / it / "pf3_fact.jpg", quality=85)
            o["PF3"] = vlm.ask(win + [sz(a) for a in ol], QPF3.format(scene=state, edit=words), max_new=700)
        json.dump(out, open(f, "w"), indent=1)
        print(it, json.dumps(o)[:500], flush=True)
    print("pred done")


def texts():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    rng = random.Random(45)
    key, lines = {}, ["# Round 45 blind text sheet: label each prediction ok / partial / no against the expected outcome", ""]
    for it, (*_, exp) in ITEMS.items():
        arms = ["PF2", "PF3"]
        rng.shuffle(arms)
        key[it] = {"X": arms[0], "Y": arms[1]}
        lines += [f"## {it}", f"expected: {exp}", f"- X: {C.clean(pr[it][arms[0]])}", f"- Y: {C.clean(pr[it][arms[1]])}", ""]
    (O / "texts_blind.md").write_text("\n".join(lines))
    json.dump(key, open(O / "texts_key.json", "w"), indent=1)
    print("texts done")


def inputs():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    for arm in ("S", "PF3", "O"):
        for it, (c, side, _, _, state, _, exp) in ITEMS.items():
            d = O / f"inputs_{arm}" / it
            d.mkdir(parents=True, exist_ok=True)
            for fn, p in (("none.mp4", O / "edit" / it / "none.mp4"), ("src.mp4", R44D / "src" / c / "src.mp4")):
                if not (d / fn).exists():
                    os.symlink(p.resolve(), d / fn)
            tail = {"S": "", "PF3": " " + C.clean(pr[it]["PF3"]), "O": " " + exp}[arm]
            (d / "prompt.txt").write_text(state + tail)
            json.dump({"pair": it, "t_e": 8, "frames": 96, "arm": f"r45 {arm}", "kind": f"insert-{side}"},
                      open(d / "meta.json", "w"))
    print("inputs done")


if __name__ == "__main__":
    {"frames": frames, "cands": cands, "pick": pick, "write": write, "pred": pred, "texts": texts,
     "inputs": inputs}[sys.argv[1]]()
