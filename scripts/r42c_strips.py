"""Round 42c blind sheets (Cosmos): per home item the edited input row, then the 6 Cosmos clips (S / PF2 / O x seeds 42 2) shuffled
A-F, with the pre-registered expected outcome. Key runs/r42/blind_cos_key.json. -> runs/r42/blind_cos/sheet_<W>.jpg"""
import json
import random
import sys
import textwrap
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r42"
sys.path.insert(0, str(R / "scripts"))
import r40_run as R40  # noqa: E402
import r40_strips as S  # noqa: E402
import r41_run as R41  # noqa: E402


def main():
    (O / "blind_cos").mkdir(exist_ok=True)
    rng = random.Random(4202)
    key = {}
    exp = {w: R40.W[w][5] for w in R40.W}
    exp.update({w: R41.FRESH[w][5] for w in R41.FRESH})
    for w in list(R40.W) + list(R41.FRESH):
        base = R40.O if w in R40.W else R / "runs/r41"
        with av.open(str(base / "edit" / w / "none.mp4")) as c:
            inp = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        clips = [(a, s) for a in ("S", "PF2", "O") for s in (42, 2)]
        rng.shuffle(clips)
        key[w] = {chr(65 + i): f"{a}_s{s}" for i, (a, s) in enumerate(clips)}
        rows = [S.row(inp, f"{w} INPUT")]
        for i, (a, s) in enumerate(clips):
            rows.append(S.row(np.load(O / f"cos_{a}" / f"{w}__cos_s{s}.npz")["gen"], chr(65 + i)))
        t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill("expected: " + exp[w], 260), fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(O / "blind_cos" / f"sheet_{w}.jpg", quality=80)
    json.dump(key, open(O / "blind_cos_key.json", "w"), indent=1)
    print("sheets done")


if __name__ == "__main__":
    main()
