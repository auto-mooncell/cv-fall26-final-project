"""Round 40: the round-39b pipeline on in-the-wild Perception Test home clips (windows from r40_frames.py).
  edit   (venv artref312): Qwen-Image-2.1 edit of pinned frame 11, pasted into all 96 frames (as rounds 37 / 38)
  write  (venv cosmos25):  none.npy -> none.mp4, check sheet runs/r40/edit_check.jpg
  pred   (venv cosmos25):  PFn text (Qwen3.5-27B: 6 edited window frames + state line + neutral edit words + 8 factual
                           frames) -> runs/r40/pred.json
  inputs (no GPU):         runs/r40/inputs_{S,PF,O}/<W> in the round-28 format (PF cleaned as in r39b_inputs.clean)
Usage: python r40_run.py edit|write|pred|inputs"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r40"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402  (mask, read, KEEP, QI)
import r38_run as R38  # noqa: E402  (WIN, FACT, QPF)

# W: (clip, region 960x544, Qwen edit prompt, edited state line, neutral edit words, expected outcome (O arm))
W = {
 "W1": ("pt_video_6400_0", [745, 205, 855, 385],
        "Remove the black TV remote control inside the red rectangle and show the pink tablecloth and the table edge there.",
        "A fixed camera films a table covered with a pink cloth, with a person sitting behind it, a white lotion bottle at the back left and a Coca-Cola bottle and a remote control at the left edge; a small orange ping-pong ball is rolling from left to right across the empty cloth toward the right edge of the table.",
        "removed the remote control at the right edge",
        "The orange ping-pong ball keeps rolling to the right across the cloth and rolls off the right edge of the table."),
 "W2": ("pt_video_6400_0", [170, 30, 270, 205],
        "Remove the white lotion bottle inside the red rectangle and show the patterned carpet behind it there.",
        "A fixed camera films a table covered with a pink cloth, with a person sitting behind it, a Coca-Cola bottle and a remote control at the left edge and a black remote control lying at the right edge; a small orange ping-pong ball is rolling from left to right across the cloth toward the remote at the right.",
        "removed the white lotion bottle",
        "The orange ping-pong ball rolls into the remote control at the right edge, bounces off it and rolls back slowly to the left."),
 "W3": ("pt_video_5_2", [550, 145, 785, 415],
        "Remove the old book inside the red rectangle and show the empty white table there.",
        "A camera looks straight down at a white table with a chewing-gum wrapper and a pen on the left and a small cup with a spoon at the top right; a person's hand has just pushed a yellow tennis ball, which is rolling from left to right across the empty table.",
        "removed the book",
        "The tennis ball keeps rolling to the right across the white table and out of view on the right."),
 "W4": ("pt_video_5_2", [200, 210, 300, 372],
        "Remove the pen and the chewing-gum wrapper inside the red rectangle and show the empty white table there.",
        "A camera looks straight down at a white table with a small cup with a spoon and an old book lying on the right; a person's hand has just pushed a yellow tennis ball, which is rolling from left to right toward the book.",
        "removed the pen and the chewing-gum wrapper",
        "The tennis ball rolls to the right into the book and stops against it."),
 "W5": ("pt_video_5878_0", [640, 290, 855, 445],
        "Remove the book inside the red rectangle and show the empty dark wooden table there.",
        "A fixed camera films a dark wooden table with a green water bottle at the left, a spoon and an apple at the back and a person standing behind it; a clear plastic bottle lying on its side is rolling from left to right across the table.",
        "removed the book",
        "The plastic bottle keeps rolling to the right across the table, past the middle of the table, and slowly comes to rest further right."),
 "W6": ("pt_video_4119_2", [700, 140, 840, 262],
        "Add a large closed brown cardboard box standing on the table inside the red rectangle.",
        "A fixed camera films a table with a patterned white cloth, with forks and a pen on it and a large closed cardboard box standing on the right part of the table; a red toy car is driving fast from left to right toward the box.",
        "added a large cardboard box",
        "The red toy car crashes into the cardboard box and stops; the box barely moves."),
 "W7": ("pt_video_449_1", [575, 235, 665, 328],
        "Add a thick hardcover book standing upright on the wooden table inside the red rectangle.",
        "A fixed camera films a wooden table with a person standing behind it, a metal cup holding pens and forks at the front and a thick book standing upright on the table; a small yellow ball is rolling fast from left to right toward the book.",
        "added a thick book standing upright",
        "The yellow ball hits the standing book and bounces back to the left; the book stays standing."),
}


def src(w):
    return O / "src" / W[w][0] / "src.mp4"


def edit(seed=42):
    import torch
    from diffusers import QwenImage21Pipeline
    pipe = QwenImage21Pipeline.from_pretrained(R37.QI, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for w, (clip, box, ptxt, *_) in W.items():
        d = O / "edit" / w
        d.mkdir(parents=True, exist_ok=True)
        if (d / "none.npy").exists():
            continue
        v = np.load(d / "src.npy") if (d / "src.npy").exists() else None
        if v is None:
            raise SystemExit(f"run frames first for {w}")
        big = Image.fromarray(v[11]).resize((1280, 720), Image.LANCZOS)
        k = 1280 / 960
        ImageDraw.Draw(big).rectangle([box[0] * k, box[1] * k, box[2] * k, box[3] * k], outline=(255, 0, 0), width=4)
        out = pipe(prompt=ptxt + R37.KEEP, image=big, num_inference_steps=40,
                   generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        out.save(d / "edit_raw.png")
        ed = np.asarray(out.convert("RGB").resize((960, 544), Image.LANCZOS), dtype=np.float32)
        delta = R37.mask(box) * (ed - v[11].astype(np.float32))
        np.save(d / "none.npy", (v.astype(np.float32) + delta[None]).round().clip(0, 255).astype(np.uint8))
        print("edit", w, flush=True)
    print("edit done")


def repaste():
    """Amendment (2026-11-07, at the edit check, before any generation): the home cameras drift a little, so adding the
    frame-11 delta to every frame leaves a see-through ghost of a removed object in the early pinned frames (W5 book, W4
    pen). Paste the edited region instead: none[k] = m * edited + (1 - m) * src[k] (same feathered 1.3x mask). Uses the
    saved Qwen output (edit_raw.png); no new edit."""
    for w, (clip, box, *_) in W.items():
        d = O / "edit" / w
        v = np.load(d / "src.npy").astype(np.float32)
        ed = np.asarray(Image.open(d / "edit_raw.png").convert("RGB").resize((960, 544), Image.LANCZOS), dtype=np.float32)
        m = R37.mask(box)
        np.save(d / "none.npy", (m[None] * ed[None] + (1 - m[None]) * v).round().clip(0, 255).astype(np.uint8))
        print("repaste", w, flush=True)
    print("repaste done")


def frames():  # venv with av: src.mp4 -> src.npy for the edit step
    for w in W:
        d = O / "edit" / w
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "src.npy", R37.read(src(w)))
    print("frames done")


def write():
    import r36_inputs as I
    tiles = []
    for w in W:
        d = O / "edit" / w
        none, s = np.load(d / "none.npy"), np.load(d / "src.npy")
        I.write(d / "none.mp4", none)
        t = Image.fromarray(np.concatenate([s[11], none[11], none[0]], 1)).resize((1440, 272))
        ImageDraw.Draw(t).text((4, 4), w, fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    Image.fromarray(np.concatenate(tiles, 0)).save(O / "edit_check.jpg", quality=85)
    print("write done")


def pred():
    import r31_predict as P
    vlm = P.VLM("qwen35")
    f = O / "pred.json"
    out = json.load(open(f)) if f.exists() else {}
    sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
    for w, (_, _, _, state, words, _) in W.items():
        if w in out:
            continue
        v = R37.read(O / "edit" / w / "none.mp4")
        fv = R37.read(src(w))
        win = [sz(v[j]) for j in R38.WIN]
        out[w] = {"PFn": vlm.ask(win + [sz(fv[min(j, len(fv) - 1)]) for j in R38.FACT],
                                 R38.QPF.format(scene=state, edit=words), max_new=250)}
        json.dump(out, open(f, "w"), indent=1)
        print(w, json.dumps(out[w]), flush=True)
    print("pred done")


def inputs():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    for arm in ("S", "PF", "O"):
        for w, (clip, _, _, state, _, exp) in W.items():
            d = O / f"inputs_{arm}" / w
            d.mkdir(parents=True, exist_ok=True)
            for fn, p in (("none.mp4", O / "edit" / w / "none.mp4"), ("src.mp4", src(w))):
                if not (d / fn).exists():
                    os.symlink(p.resolve(), d / fn)
            tail = {"S": "", "PF": " " + C.clean(pr[w]["PFn"]), "O": " " + exp}[arm]
            (d / "prompt.txt").write_text(state + tail)
            json.dump({"pair": w, "t_e": 8, "frames": 96, "arm": f"r40 {arm}", "clip": clip}, open(d / "meta.json", "w"))
    print("inputs done")


if __name__ == "__main__":
    {"frames": frames, "edit": edit, "repaste": repaste, "write": write, "pred": pred, "inputs": inputs}[sys.argv[1]]()
