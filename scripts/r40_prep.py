"""Round 40 prep (no GPU): for the 24 Perception Test launch clips of round 30 (runs/r30/inputs_p/<P>/src.mp4, round-28
format, pinned frame 11 = switch), an 8-frame strip of the real clip (to choose edits with a clear consequence) and the
switch frame with a 40 px grid (for edit regions). -> runs/r40/strips_<k>.jpg (8 items each), runs/r40/grids/<P>.jpg"""
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r38_prep as P38  # noqa: E402  (grid helper)

KS = (0, 11, 20, 32, 48, 64, 80, 95)


def main():
    out = R / "runs/r40"
    (out / "grids").mkdir(parents=True, exist_ok=True)
    strips = []
    for d in sorted((R / "runs/r30/inputs_p").iterdir()):
        with av.open(str(d / "src.mp4")) as c:
            v = [x.to_ndarray(format="rgb24") for x in c.decode(video=0)]
        lab = d.name.replace("P_pt_video_", "")
        st = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[min(k, len(v) - 1)]).resize((240, 136))) for k in KS], 1))
        ImageDraw.Draw(st).rectangle([0, 0, 90, 14], fill=(0, 0, 0))
        ImageDraw.Draw(st).text((3, 2), lab, fill=(255, 255, 0))
        strips.append(np.asarray(st))
        Image.fromarray(P38.grid(v[11], lab)).save(out / "grids" / f"{lab}.jpg", quality=85)
    for k in range(0, len(strips), 8):
        Image.fromarray(np.concatenate(strips[k:k + 8], 0)).save(out / f"strips_{k // 8}.jpg", quality=85)
    print("prep done", len(strips))


if __name__ == "__main__":
    main()
