"""Round 99 blind sheets: per video, SOURCE row then the candidates under shuffled letters (Kiwi-Edit K, ours = the
category's route output; region categories: R85 and R100; plus the unedited source copy SRC as the judge control),
8 frames each over the 81-frame window. Key rng 9999 (runs/r99/blind_key.json, opened only after the scores).
Per category: runs/r99/blind/<cat>/{<vid>.jpg, rubric.txt (Kiwi-Edit's OpenVE rubric for the category), items.json}.
usage: R52_RUN=runs/r99 r99_sheets.py CAT [CAT ...]"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402

REGION = ("local_change", "creative_edit", "background_change", "global_style")


def rubric(cat):
    src = (C.R / "runs/r52/eval_openve_gemini.py").read_text()
    name = {"global_style": "GLOBAL_STYLE", "local_change": "LOCAL_CHANGE", "background_change": "BACKGROUND_CHANGE",
            "local_remove": "LOCAL_REMOVE", "local_add": "LOCAL_ADD", "subtitle_edit": "SUBTITLE", "creative_edit": "CREATIVE"}[cat]
    m = re.search(name + r'\w*\s*=\s*("""|\'\'\')(.*?)\1', src, re.S)
    return m.group(2) if m else None


def arms(cat):
    if cat == "global_style":
        return ("K", "R9", "SRC")  # round 99i: free tokens start from the palette-graded source
    if cat == "creative_edit":
        return ("K", "R7", "SRC")  # round 99g
    return ("K", "R3", "SRC") if cat in REGION else ("K", "ours", "SRC")  # 99c: R3 for change / creative / background, R2 for style


def video(vid, arm):
    if arm == "SRC":
        return C.src(vid)
    return np.load(C.O / arm / f"{vid}.npz")["gen"]


def row(v, lab):
    ks = np.round(np.linspace(0, len(v) - 1, 8)).astype(int)
    im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[k]).resize((240, 136), Image.BILINEAR)) for k in ks], 1))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 12 * len(lab) + 8, 16], fill=(0, 0, 0))
    d.text((4, 2), lab, fill=(255, 255, 0))
    return np.asarray(im)


def main(cats):
    kp = C.O / "blind_key.json"
    key = json.load(open(kp)) if kp.exists() else {}
    rng = random.Random(9999)
    its = C.items()
    for vid in sorted(its):  # the key covers every video, fixed before any sheet
        if vid not in key or sorted(key[vid].values()) != sorted(arms(its[vid]["cat"])):
            a = list(arms(its[vid]["cat"]))
            rng.shuffle(a)
            key[vid] = {chr(65 + j): x for j, x in enumerate(a)}
    json.dump(key, open(kp, "w"), indent=1)
    for cat in cats:
        d = C.O / "blind" / cat
        d.mkdir(parents=True, exist_ok=True)
        r = rubric(cat)
        (d / "rubric.txt").write_text(r if r else "RUBRIC NOT FOUND")
        meta = {}
        for vid in sorted(v for v in its if its[v]["cat"] == cat):
            ok = all(x == "SRC" or (C.O / x / f"{vid}.npz").exists() for x in key[vid].values())
            if not ok:
                print("skip (missing arm)", vid, flush=True)
                continue
            rows = [row(C.src(vid), "SOURCE (unedited input)")]
            for L in sorted(key[vid]):
                rows.append(row(video(vid, key[vid][L]), L))
            Image.fromarray(np.concatenate(rows, 0)).save(d / f"{vid}.jpg", quality=85)
            meta[vid] = {"instruction": its[vid]["prompt"], "letters": sorted(key[vid])}
            print("sheet", vid, flush=True)
        json.dump(meta, open(d / "items.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
