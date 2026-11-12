"""Round 58 add diagnostic: how intact is the rest of the video? For each addcam video and arm (K, A, B), PSNR against the
source outside the tracked edit region (r52_track mask dilated by 24 px at 640x360, upscaled), per frame; reported for
frames 0-11 (A's pinned prefix) and 12-80. -> runs/r58/fid58c.json"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402
import r51_common as C51  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402

ARMS = [a for a in (sys.argv[1:] or ["K", "A", "B", "R", "S", "I", "F90", "I50", "I85", "D30", "D10", "V95"])]
out = {}
for vid, it in sorted(C.items().items()):
    if it["sub"] != "addcam":
        continue
    m = C51.unpack(np.load(C.O / "tracks" / f"{vid}.npz")["mask"]).astype(bool)        # 81 x 360 x 640
    keep = np.stack([~binary_dilation(f, iterations=24) for f in m])
    keep = np.stack([np.asarray(Image.fromarray(k.astype(np.uint8) * 255).resize((C.W, C.H))) > 127 for k in keep])
    s = C.src(vid).astype(np.float32)
    row = {}
    for a in ARMS:
        if not (C.O / a / f"{vid}.npz").exists():
            continue
        g = np.load(C.O / a / f"{vid}.npz")["gen"].astype(np.float32)
        ps = []
        for k in range(C.NF):
            mse = ((g[k] - s[k]) ** 2).mean(-1)[keep[k]].mean()
            ps.append(float(10 * np.log10(255 ** 2 / max(mse, 1e-6))))
        row[a] = {"pre": round(float(np.mean(ps[:12])), 2), "post": round(float(np.mean(ps[12:])), 2), "last": round(ps[-1], 2)}
    out[vid] = row
    print(vid, row, flush=True)
for a in ARMS:
    rs = [r for r in out.values() if a in r]
    if len(rs) < len(out):
        print(a, "missing", len(out) - len(rs)); continue
    print(a, "mean pre", round(np.mean([r[a]["pre"] for r in rs]), 2), "post", round(np.mean([r[a]["post"] for r in rs]), 2), "last", round(np.mean([r[a]["last"] for r in rs]), 2))
json.dump(out, open(C.O / os.environ.get("FID_OUT", "fid58c.json"), "w"), indent=1)
