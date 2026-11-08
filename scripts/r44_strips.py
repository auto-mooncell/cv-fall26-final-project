"""Round 44 blind sheets: per item the ORIGINAL (unedited) window, the edited INPUT, then the 9 H3 clips (S / PF2 / O x
seeds 42 2 3) shuffled A-I, and the pre-registered expected outcome. Key runs/r44/blind_key.json (do not open before
the labels are written). -> runs/r44/blind/sheet_<item>.jpg"""
import json
import random
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r44"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402  (read)
import r40_strips as S  # noqa: E402  (row)
import r44_run as R44  # noqa: E402  (ITEMS, DROP)


def main():
    (O / "blind").mkdir(exist_ok=True)
    rng = random.Random(44)
    key = {}
    for it, (kind, _, _, _, _, exp) in R44.ITEMS.items():
        if it in R44.DROP:
            continue
        clips = [(a, s) for a in ("S", "PF2", "O") for s in (42, 2, 3)]
        rng.shuffle(clips)
        key[it] = {chr(65 + i): f"{a}_s{s}" for i, (a, s) in enumerate(clips)}
        rows = [S.row(R37.read(O / "src" / it / "src.mp4"), f"{it} ORIGINAL"),
                S.row(R37.read(O / "edit" / it / "none.mp4"), f"{it} INPUT ({kind})")]
        for i, (a, s) in enumerate(clips):
            rows.append(S.row(np.load(O / f"h3_{a}" / f"{it}__f3_s{s}.npz")["gen"], chr(65 + i)))
        t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill("expected: " + exp, 260), fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(O / "blind" / f"sheet_{it}.jpg", quality=80)
        print("sheet", it, flush=True)
    json.dump(key, open(O / "blind_key.json", "w"), indent=1)
    print("sheets done")


if __name__ == "__main__":
    main()
