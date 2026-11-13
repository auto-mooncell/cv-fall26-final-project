"""Round 69 set R (pre-registered): the round-49 L route on >= 60 new fixed-camera removal edits (runs/r69/rm).
The round-44 / round-49 modules are reused unchanged by pointing them at runs/r69/rm. The one change: the state line
is "A fixed camera films the following scene. " + a Qwen3-VL-32B caption of the edited frame 11 (the round-56 caption
prompt), because 60+ hand-written state lines are not practical.
  frames  (cosmos25):   runs/r69/rm/edit/<it>/src.npy
  edit    (artref312):  Qwen-Image removal of frame 11 in the box, static paste (r44_run.edit; seed 42, redo seeds in SEED)
  write   (cosmos25):   none.mp4 + edit_check_<k>.jpg
  caption (cosmos25):   Qwen3-VL caption of the edited frame 11 -> runs/r69/rm/caption.json
  pred    (cosmos25):   PF2 text (Qwen3.5-27B, r44_run.pred) -> runs/r69/rm/pred.json
  inputs  (no GPU):     runs/r69/rm/inputs_L/<it>/{none.mp4, src.mp4, prompt.txt, meta.json}
  prompts (no GPU):     runs/r69/rm/prompts.json (SAM 2 'removed' box on frame 11, for the baselines' masks)
Usage: python r69_rm_run.py frames|edit|write|caption|pred|inputs|prompts"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r69/rm"
sys.path.insert(0, str(R / "scripts"))
import r44_run as R44  # noqa: E402

ITEMS = {k: v for k, v in json.load(open(O / "items.json")).items() if not v.get("dropped")}
SEED = json.load(open(O / "seed_redo.json")) if (O / "seed_redo.json").exists() else {}
CAP = ("Describe this scene for a video generator in 1-2 plain sentences: the setting and every object with its colour and "
       "position. Do not describe motion or the camera.")


def state(it):
    cp = json.load(open(O / "caption.json")) if (O / "caption.json").exists() else {}
    return "A fixed camera films the following scene. " + cp.get(it, "").strip()


R44.O, R44.SEED, R44.MASKTOP, R44.DROP = O, SEED, {}, set()
R44.ITEMS = {k: (v["side"], v["box"], v["qwen"], state(k), v["words"], v["O"]) for k, v in ITEMS.items()}
R44.src = lambda it: R / ITEMS[it]["src"] / "src.mp4"


def frames():
    for it, v in ITEMS.items():
        d = O / "edit" / it
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "src.npy").exists():
            np.save(d / "src.npy", R44.R37.read(R / v["src"] / "src.mp4"))
    print("frames done", len(ITEMS))


def write():
    import r36_inputs as I
    tiles = []
    for it, v in ITEMS.items():
        d = O / "edit" / it
        if not (d / "none.npy").exists():
            print("skip (no edit)", it)
            continue
        none, s = np.load(d / "none.npy"), np.load(d / "src.npy")
        if not (d / "none.mp4").exists():
            I.write(d / "none.mp4", none)
        b = v["box"]
        cr = (max(0, b[0] - 120), max(0, b[1] - 80), min(960, b[2] + 120), min(544, b[3] + 80))
        s11 = Image.fromarray(s[11]).copy()
        ImageDraw.Draw(s11).rectangle(b, outline=(255, 0, 0), width=3)
        t = Image.fromarray(np.concatenate([
            np.asarray(s11.resize((480, 272))), np.asarray(Image.fromarray(none[11]).resize((480, 272))),
            np.asarray(Image.fromarray(none[11]).crop(cr).resize((480, 272))),
            np.asarray(Image.fromarray(s[11]).crop(cr).resize((480, 272)))], 1))
        ImageDraw.Draw(t).text((4, 4), f"{it} {v['side']}: original 11 + box | edited 11 | edited zoom | original zoom",
                               fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    for j in range(0, len(tiles), 6):
        Image.fromarray(np.concatenate(tiles[j:j + 6], 0)).save(O / f"edit_check_{j // 6}.jpg", quality=85)
    print("write done", len(tiles))


def caption():
    import r31_predict as P
    f = O / "caption.json"
    out = json.load(open(f)) if f.exists() else {}
    m = None
    for it in ITEMS:
        if it in out or not (O / "edit" / it / "none.npy").exists():
            continue
        m = m or P.VLM("qwen3vl")
        out[it] = m.ask([Image.fromarray(np.load(O / "edit" / it / "none.npy")[11])], CAP, max_new=100)
        json.dump(out, open(f, "w"), indent=1)
        print(it, out[it], flush=True)
    print("caption done")


def pred():
    R44.pred()


def inputs():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    n = 0
    for it, v in ITEMS.items():
        if it not in pr:
            continue
        d = O / "inputs_L" / it
        d.mkdir(parents=True, exist_ok=True)
        for fn, p in (("none.mp4", O / "edit" / it / "none.mp4"), ("src.mp4", R / v["src"] / "src.mp4")):
            if not (d / fn).exists():
                os.symlink(p.resolve(), d / fn)
        (d / "prompt.txt").write_text(state(it) + " " + C.clean(pr[it]["PF2"]))
        json.dump({"pair": it, "t_e": 8, "frames": 96, "arm": "r69 L", "kind": f"remove-{v['side']}"},
                  open(d / "meta.json", "w"))
        n += 1
    print("inputs done", n)


def prompts():
    out = {f"r69_{it}": {"track": {"removed": {"frame": 11, "box": v["box"]}}} for it, v in ITEMS.items()}
    json.dump(out, open(O / "prompts.json", "w"), indent=1)
    print("prompts", len(out))


if __name__ == "__main__":
    {"frames": frames, "edit": R44.edit, "write": write, "caption": caption, "pred": pred, "inputs": inputs,
     "prompts": prompts}[sys.argv[1]]()
