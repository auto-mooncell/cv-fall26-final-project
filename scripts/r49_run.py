"""Round 49: the full elicitation layer end to end on new fixed-camera clips (pre-registration in RESEARCH.md round 49).
Routing by the edit request: remove -> Qwen region edit (round 44) -> PF2 text (round 41/44, unchanged);
insert -> Qwen crop edit (round 44i, 4 seeds, pick by look) -> contact module (round 47) -> PF4 text (round 47).
Code is reused unchanged by pointing the round-44 / round-48 modules at runs/r49 and these items.
  frames (cosmos25):     runs/r49/edit/<it>/src.npy for every item
  edit (artref312):      removals, seed 42 (gate redo seed 7 via SEED)
  cands [IT..] (artref312): inserts, 4 seeds -> runs/r49/ins/<it>/
  pick IT SEED / write (cosmos25): none.npy for inserts / none.mp4 + edit_check_*.jpg for all
  contact (cosmos25):    inserts -> runs/r49/contact.json
  pred (cosmos25):       PF2 for removals, PF4 for inserts -> runs/r49/pred.json
  texts / inputs:        runs/r49/texts.md, runs/r49/inputs_{S,L,O}/<it>   (L = the layer's text, whichever route)
Usage: python r49_run.py frames|edit|cands [IT..]|pick IT SEED|write|contact|pred|texts|inputs"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r49"
sys.path.insert(0, str(R / "scripts"))
import r44_run as R44  # noqa: E402
import r48_run as R48  # noqa: E402

ITEMS = json.load(open(O / "items.json"))
REM = {k: v for k, v in ITEMS.items() if v["kind"] == "remove"}
INS = {k: v for k, v in ITEMS.items() if v["kind"] == "insert"}
SEED = {}  # removal gate redo seeds, filled at the edit check

# point the reused modules at round 49
R44.O, R44.SEED, R44.MASKTOP, R44.DROP = O, SEED, {}, set()
R44.ITEMS = {k: (v["side"], v["box"], v["qwen"], v["state"], v["words"], v["O"])
             for k, v in REM.items()}
R44.src = lambda it: R / ITEMS[it]["src"] / "src.mp4"
R48.O, R48.ITEMS = O, INS


def frames():
    for it, v in ITEMS.items():
        d = O / "edit" / it
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "src.npy").exists():
            np.save(d / "src.npy", R44.R37.read(R / v["src"] / "src.mp4"))
    print("frames done")


def write():
    import r36_inputs as I
    tiles = []
    for it, v in ITEMS.items():
        d = O / "edit" / it
        none, s = np.load(d / "none.npy"), np.load(d / "src.npy")
        I.write(d / "none.mp4", none)
        b = v["box"]
        cr = (max(0, b[0] - 120), max(0, b[1] - 80), min(960, b[2] + 120), min(544, b[3] + 80))
        ks = v.get("kstar", 40)
        t = Image.fromarray(np.concatenate([
            np.asarray(Image.fromarray(s[11]).resize((480, 272))), np.asarray(Image.fromarray(none[11]).resize((480, 272))),
            np.asarray(Image.fromarray(none[11]).crop(cr).resize((480, 272))),
            np.asarray(Image.fromarray(none[0]).resize((480, 272))),
            np.asarray(Image.fromarray(s[ks]).crop(cr).resize((480, 272)))], 1))
        ImageDraw.Draw(t).text((4, 4), f"{it} {v['kind']} {v['side']}: original 11 | edited 11 | zoom | edited 0 | "
                                       f"original {ks} zoom", fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    for j in range(0, len(tiles), 5):
        Image.fromarray(np.concatenate(tiles[j:j + 5], 0)).save(O / f"edit_check_{j // 5}.jpg", quality=85)
    print("write done")


def pred():
    R44.pred()   # PF2 for the removals (skips items already in pred.json)
    R48.pred()   # PF4 for the inserts (reads contact.json)
    print("pred done (both routes)")


def layer_text(pr, it):
    return pr[it]["PF2"] if ITEMS[it]["kind"] == "remove" else pr[it]["PF4"]


def texts():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    lines = ["# Round 49 text sheet: layer text (PF2 for removals, PF4 for inserts) vs expected", ""]
    for it, v in ITEMS.items():
        lines += [f"## {it} ({v['kind']}, {v['side']})", f"expected: {v['O']}",
                  f"- fact: {pr[it].get('fact', '-')}", f"- L: {C.clean(layer_text(pr, it))}", ""]
    (O / "texts.md").write_text("\n".join(lines))
    print("texts done")


def inputs():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    for arm in ("S", "L", "O"):
        for it, v in ITEMS.items():
            d = O / f"inputs_{arm}" / it
            d.mkdir(parents=True, exist_ok=True)
            for fn, p in (("none.mp4", O / "edit" / it / "none.mp4"), ("src.mp4", R / v["src"] / "src.mp4")):
                if not (d / fn).exists():
                    os.symlink(p.resolve(), d / fn)
            tail = {"S": "", "L": " " + C.clean(layer_text(pr, it)), "O": " " + v["O"]}[arm]
            (d / "prompt.txt").write_text(v["state"] + tail)
            json.dump({"pair": it, "t_e": 8, "frames": 96, "arm": f"r49 {arm}", "kind": f"{v['kind']}-{v['side']}"},
                      open(d / "meta.json", "w"))
    print("inputs done")


if __name__ == "__main__":
    {"frames": frames, "edit": R44.edit, "cands": R48.cands, "pick": R48.pick, "write": write, "contact": R48.contact,
     "pred": pred, "texts": texts, "inputs": inputs}[sys.argv[1]]()
