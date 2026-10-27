"""Zone masks (src/zone.py, ZONE_DILATE respected) of pseudo-pairs for h3_edit.py, whose venv has no OpenCV.
Usage: h3_prep_zone.py OUTDIR PAIR.npz [...]  -> OUTDIR/{stem}.npz with key zone (np.packbits of the T x H x W bool mask)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/path/to/project/src")
from zone import zone_mask  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for f in map(Path, sys.argv[2:]):
    d = np.load(f)
    z = zone_mask(d["source"], d["cond"], int(d["t_e"]))
    np.savez_compressed(out / f"{f.stem}.npz", zone=np.packbits(z.reshape(-1)))
print("zones", len(sys.argv) - 2)
