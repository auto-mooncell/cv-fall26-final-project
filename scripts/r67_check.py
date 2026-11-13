"""round 67: numeric sanity of baseline clips without looking at them (blind): mean |clip - source| inside / outside the
removal mask, frames 0..95 (360x640). usage: python r67_check.py METHOD"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C
m = sys.argv[1]
its = C.items()
for p in sorted((C.O / m).glob("*.npz")):
    i, s = p.stem.split("__s")
    v = its[i]
    g = np.load(p)["gen"].astype(np.float32)
    src = np.stack([np.asarray(Image.fromarray(f).resize((640, 360), Image.BILINEAR)) for f in C.src(v)]).astype(np.float32)
    mk = C.removal_masks(i, v, dil=0) if v["kind"] == "remove" else C.edit_masks(v, dil=0)
    mk = np.stack([np.asarray(Image.fromarray(f.astype(np.uint8)).resize((640, 360), Image.NEAREST)) > 0 for f in mk])
    d = np.abs(g - src).mean(-1)
    print(f"{i:16s} s{s:3s} in {d[mk].mean():6.1f} out {d[~mk].mean():5.1f} mean {g.mean():5.1f} shape {g.shape}")
