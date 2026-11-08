"""Round 41b blind sheets: per home item the edited input row, then 5 clips shuffled A-E: PF2 s42 / s2 / s3, one S and
one O clip (s42; W1-W7 from runs/r40, W8/W10/W11 from runs/r41). Key runs/r41/blind_key_41b.json. -> runs/r41/blind/"""
import json
import random
import sys
import textwrap
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r41"
sys.path.insert(0, str(R / "scripts"))
import r40_run as R40  # noqa: E402
import r40_strips as S  # noqa: E402
import r41_run as R41  # noqa: E402


def main():
    (O / "blind").mkdir(exist_ok=True)
    rng = random.Random(411)
    key = {}
    exp = {w: R40.W[w][5] for w in R40.W}
    exp.update({w: R41.FRESH[w][5] for w in R41.FRESH})
    for w in list(R40.W) + list(R41.FRESH):
        base = R40.O if w in R40.W else O
        with av.open(str(base / "edit" / w / "none.mp4")) as c:
            inp = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        clips = [("PF2", O / "h3_PF2", s) for s in (42, 2, 3)] + [("S", base / "h3_S", 42), ("O", base / "h3_O", 42)]
        rng.shuffle(clips)
        key[w] = {chr(65 + i): f"{a}_s{s}" for i, (a, _, s) in enumerate(clips)}
        rows = [S.row(inp, f"{w} INPUT")]
        for i, (a, d, s) in enumerate(clips):
            rows.append(S.row(np.load(d / f"{w}__f3_s{s}.npz")["gen"], chr(65 + i)))
        t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill("expected: " + exp[w], 260), fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(O / "blind" / f"sheet_{w}.jpg", quality=80)
    json.dump(key, open(O / "blind_key_41b.json", "w"), indent=1)
    print("sheets done")


if __name__ == "__main__":
    main()
