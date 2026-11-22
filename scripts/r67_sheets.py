"""Round 67 blind sheets (ROSE + Bernini vs the round-51 Kiwi-Edit anchor; derived from r64_sheets.py). Round 64 blind sheets (EffectErase vs the round-57 MiniMax anchor, removals only; derived from r57_sheets.py). Round 57 blind sheets (derived from r51_sheets.py) for the round-57 baseline clips (the S / L / O clips keep their round labels). Per edit: ORIGINAL, INPUT,
then the baseline clips shuffled under letters: Copy once (inserts only; deterministic, its label counts for all 3 seeds),
VACE x3, Kiwi x3, VOID x3 (removals only). Full sheet = 8 frames per clip (r40_strips.row); zoom sheet = 300x200 crop
that follows the edit point through each clip with that clip's own camera estimate (r50_stab.camera; identity for the
fixed-camera round 49), frames 11, k0-6 .. k0+36, 95. Key runs/r51/blind_key.json (rng 5151; not opened before labels).
-> runs/r51/blind/{sheet,zoom}_<id>.jpg. Usage (cosmos25 + cv headless): [ONLY="id .."] python r51_sheets.py"""
import json
import os
import random
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402
import r40_strips as S  # noqa: E402  (row)
import r50_stab as ST  # noqa: E402  (camera)

B82 = bool(os.environ.get("R82"))
B83 = bool(os.environ.get("R83"))
B100 = bool(os.environ.get("R100"))
B151 = bool(os.environ.get("R151"))  # round 151 (T2): the 27 round-82 consequence edits, every method seed 42, one session
OUT = C.R / ("runs/r151" if B151 else "runs/r100" if B100 else "runs/r83" if B83 else "runs/r82" if B82 else "runs/r67b" if os.environ.get("R67B") else "runs/r67")
B67 = bool(os.environ.get("R67B"))
K0 = {"P141rm": 28, "P141null": 28, "P130rm": 22, "P40null": 20, "T3rm": 60, "D4rm": 30, "C6null": 50, "T3null": 50}


def clips_for(v):
    # round 67 (amendment 11-13): Bernini seed 42 + the round-51 Kiwi-Edit seed-42 clip (anchor) on all edits,
    # ROSE x3 (all seeds, already run) on removals
    if B151:
        c = [(m, 42) for m in ("Z", "bernini", "kiwi", "lucy", "streamedit", "vace")]
        return c + ([(m, 42) for m in ("rose", "effecterase", "minimax", "void")] if v["kind"] == "remove" else [("copy", 42)])
    if B100:  # round 100: removals only; Z100 / Z100L (ROSE condition) vs round-82 Z and ROSE, 3 seeds each
        return [(m, s) for m in ("Z100", "Z100L", "Z", "rose") for s in C.SEEDS] if v["kind"] == "remove" else []
    c = [("bernini", 42), ("kiwi", 42)]
    if B83:  # round 83: Z83 (s42; s2 / s3 on removals), Z82 s42, the round-49 L s42 anchor
        c += [("Z83", s) for s in (C.SEEDS if v["kind"] == "remove" else [42])] + [("Z", 42), ("L", 42)]
    elif B82:  # round 82: the routed workflow Z (s42 everywhere, all 3 seeds on removals) + the round-49 L s42 anchor
        c += [("Z", s) for s in (C.SEEDS if v["kind"] == "remove" else [42])] + [("L", 42)]
    elif B67:  # round 67b: our L clips labelled in the same session (L42 everywhere, all 3 seeds on removals)
        c += [("L", s) for s in (C.SEEDS if v["kind"] == "remove" else [42])]
    return c + ([("rose", s) for s in C.SEEDS] if v["kind"] == "remove" else [])


def key_all(its):
    rng = random.Random(15151 if B151 else 67100 if B100 else 6783 if B83 else 6782 if B82 else 6768 if B67 else 6767)
    key = {}
    for i, v in its.items():
        c = clips_for(v)
        rng.shuffle(c)
        key[i] = {chr(65 + j): f"{m}_s{s}" for j, (m, s) in enumerate(c)}
    return key


def path(i, m, s):
    if m == "Z":
        return C.R / "runs/r82/Z" / f"{i}__s{s}.npz"
    if m in ("Z100", "Z100L"):
        return C.R / "runs/r100" / m / f"{i}__s{s}.npz"
    if m == "Z83":
        return C.R / "runs/r83/Z" / f"{i}__s{s}.npz"
    if m == "L":
        v = C.items()[i]
        return Path(v["rdir"]) / "h3_L" / f"{v['item']}__f3_s{s}.npz"
    return C.O / m / f"{i}__s{s}.npz"


def gen(i, m, s):
    g = np.load(path(i, m, s))["gen"]
    return np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BILINEAR)) for f in g])


def full(i, v, key):
    rows = [S.row(C.src(v), f"{i} ORIGINAL"), S.row(C.none(v), f"{i} INPUT ({v['side']})")]
    for L in sorted(key):
        m, s = key[L].split("_s")
        rows.append(S.row(gen(i, m, s), L))
    t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
    ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill("expected: " + v["O"], 260), fill=(0, 255, 255))
    Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(OUT / "blind" / f"sheet_{i}.jpg", quality=80)


def zoom(i, v, key, pr):
    e = pr[i]
    b = e.get("anchor_box") or e["vacated_box"]
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    k0 = K0.get(v["item"], v.get("kstar", 30))
    ks = [11] + [int(np.clip(k0 - 6 + 6 * j, 12, 94)) for j in range(8)] + [95]
    eye = np.repeat(np.eye(3)[None], 96, 0)

    def H(fv):
        return eye if v["round"] == "r49" else ST.camera(fv)

    def row(fv, Hk, lab):
        tiles = []
        for k in ks:
            if abs(np.linalg.det(Hk[k])) < 1e-6:
                x, y = cx, cy
            else:
                p = Hk[k] @ np.array([cx, cy, 1.0])
                x, y = p[0] / p[2], p[1] / p[2]
            x0, y0 = int(np.clip(x - 150, 0, 660)), int(np.clip(y - 100, 0, 344))
            tiles.append(fv[k][y0:y0 + 200, x0:x0 + 300])
        im = Image.fromarray(np.concatenate(tiles, 1))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
        d.text((3, 2), lab, fill=(255, 255, 0))
        return np.asarray(im)

    src = C.src(v)
    Hs = eye if v["round"] == "r49" else np.load(Path(v["rdir"]) / "edit" / v["item"] / "H.npy")
    rows = [row(src, Hs, f"{i} ORIGINAL"), row(C.none(v), Hs, "INPUT")]
    for L in sorted(key):
        m, s = key[L].split("_s")
        g = gen(i, m, s)
        rows.append(row(g, H(g), L))
    hdr = Image.new("RGB", (rows[0].shape[1], 16), (20, 20, 20))
    ImageDraw.Draw(hdr).text((4, 2), "frames " + " ".join(map(str, ks)), fill=(0, 255, 255))
    Image.fromarray(np.concatenate([np.asarray(hdr)] + rows, 0)).save(OUT / "blind" / f"zoom_{i}.jpg", quality=85)


def main():
    its = C.items()
    if B151:
        its = {i: v for i, v in its.items() if i in json.load(open(C.R / "runs/r82/route.json"))}
    pr = json.load(open(C.O / "prompts.json"))
    (OUT / "blind").mkdir(parents=True, exist_ok=True)
    key = key_all(its)
    if not (OUT / "blind_key.json").exists():
        json.dump(key, open(OUT / "blind_key.json", "w"), indent=1)
    only = os.environ.get("ONLY", "").split()
    for i, v in its.items():
        if only and i not in only:
            continue
        need = [(m, s) for m, s in clips_for(v)]
        if not need:
            continue
        if not all(path(i, m, s).exists() for m, s in need):
            print("skip (clips missing)", i, flush=True)
            continue
        full(i, v, key[i])
        zoom(i, v, key[i], pr)
        print("sheet", i, flush=True)


if __name__ == "__main__":
    main()
