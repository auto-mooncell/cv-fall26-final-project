"""Comparison page section 2 (every video 5 x 6 with every method): the 8 held-out duck pseudo-pairs
(data/pairs_real/test_heldout, 480x272, 12 fps, 49 frames) as 24 fps input dirs for the methods that read videos
(e2e_real.py, r25_h3real19.py): frames doubled (98 -> 96), upscaled to 960x544, t_e = 2 x t_e12; src = source,
none = cond (pasted object, the rest as in the source), physics = target. prompt.txt = neutral duck scene + the insert
as a real rigid object (no colour: the pasted primitives vary). pairs_held8/ = links to the 8 npz for the held-out-format
methods. Usage: python (cv2 + imageio-ffmpeg) r25_held_inputs.py"""
import json
import os
from pathlib import Path

import cv2
import imageio.v2 as iio2
import numpy as np

R = Path("/path/to/project")
SRC = R / "data/pairs_real/test_heldout"
OUT, PD = R / "runs/r25/inputs_held", R / "runs/r25/pairs_held8"
SCENE = ("A fixed camera films a light wooden coffee table indoors in front of a yellow sofa. A yellow rubber duck stands "
         "on the right side of the table. A dark ball rolls on the table. ")
OBJ = {"box": "A small solid cube stands on the table; it is a real, rigid object.",
       "ball": "A ball rests on the table; it is a real, rigid object.",
       "plank": "A long thin stick lies flat on the table; it is a real, rigid object.",
       "stroke": "A thick line is painted on the table surface."}


def up(v):
    v = np.repeat(v, 2, 0)[:96]
    return [cv2.resize(x, (960, 544), interpolation=cv2.INTER_CUBIC) for x in v]


def main():
    PD.mkdir(parents=True, exist_ok=True)
    for i in range(8):
        stem = f"pair_piq_ball_hits_duck_center_{i:04d}"
        z = np.load(SRC / f"{stem}.npz")
        meta = json.loads(bytes(z["meta"]).decode())
        kind = meta["iv"]["type"] if isinstance(meta["iv"], dict) else meta["iv"].split("'type': '")[1].split("'")[0]
        name = stem[5:]
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        for k, key in (("src", "source"), ("none", "cond"), ("physics", "target")):
            iio2.mimwrite(str(d / f"{k}.mp4"), up(z[key]), fps=24, codec="libx264", quality=9, macro_block_size=16)
        (d / "meta.json").write_text(json.dumps({"pair": name, "t_e": int(z["t_e"]) * 2, "frames": 96, "kind": kind}))
        (d / "prompt.txt").write_text(SCENE + OBJ[kind])
        link = PD / f"pair_{name}.npz"
        if not link.exists():
            os.symlink(SRC / f"{stem}.npz", link)
        print(name, kind, "t_e24", int(z["t_e"]) * 2, flush=True)


if __name__ == "__main__":
    main()
