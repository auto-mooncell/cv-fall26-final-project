"""Round 28 reading strips (venv sgr_vdn_h3). runs/r28/strips/<group>.jpg: per pair rows = real/input video, H3 s42, H3 s2;
columns = frames 11 (last pinned), 16, 22, 30, 40, 54, 72, 95; 320 x 180 cells."""
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r28"
KS = (11, 16, 22, 30, 40, 54, 72, 95)
SW, SH = 320, 180


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def cell(f):
    return np.asarray(Image.fromarray(f).resize((SW, SH)))


def main(groups):
    (O / "strips").mkdir(exist_ok=True)
    dirs = {d.name: d for sub in ("inputs", "inputs_d") for d in (O / sub).iterdir()}
    pairs = sorted(dirs)
    for g in groups:
        sel = [p for p in pairs if p.startswith(g)]
        rows, labels = [], []
        for p in sel:
            ref = read(dirs[p] / ("src.mp4" if p[0] in "AD" else "none.mp4"))
            vids = [(ref, "real" if p[0] in "AD" else "input")]
            for s in (42, 2):
                f = O / "h3" / f"{p}__f3_s{s}.npz"
                vids.append((np.load(f)["gen"] if f.exists() else np.full_like(ref, 60), f"H3 s{s}" + ("" if f.exists() else " missing")))
            for v, lab in vids:
                rows.append(np.concatenate([cell(v[min(k, len(v) - 1)]) for k in KS], 1))
                labels.append(f"{p}  {lab}")
        im = Image.fromarray(np.concatenate(rows, 0))
        dr = ImageDraw.Draw(im)
        for i, t in enumerate(labels):
            dr.rectangle([0, i * SH, 7 * len(t) + 8, i * SH + 13], fill=(0, 0, 0))
            dr.text((3, i * SH + 1), t, fill=(255, 255, 0))
        for c, k in enumerate(KS):
            dr.text((c * SW + SW - 40, 2), f"f{k}", fill=(0, 255, 255))
        im.save(O / "strips" / f"{g.rstrip('_')}.jpg", quality=82)
        print(g, len(sel), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
