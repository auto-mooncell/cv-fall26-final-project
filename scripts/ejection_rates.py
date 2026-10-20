"""Ejection-proxy rate (object moves > 0.5 r within 2 frames of t_e) per shard directory given on the command line."""
import sys
from pathlib import Path
import numpy as np
for d in sys.argv[1:]:
    tot = ej = 0
    for f in sorted(Path(d).glob("shard_*.npz")):
        z = np.load(f)
        S = len(z["t_e"]); ar = np.arange(S)
        te = np.minimum(z["t_e"] + 2, z["src_uv"].shape[2] - 1)
        dist = np.linalg.norm(z["tgt_uv"][ar, :, te] - z["src_uv"][ar, :, te], axis=-1)
        e = ((dist > 0.5 * np.maximum(z["r_px"], 2)) & z["obj_mask"]).any(1)
        tot += S; ej += int(e.sum())
    print(f"{d}: {tot} samples, ejection proxy {ej / max(tot, 1):.3f}", flush=True)
    if len(sys.argv) > 1 and d.endswith("/new") and ej / max(tot, 1) > 0.05:
        sys.exit("overlap rejection does not remove ejections -- stop")
