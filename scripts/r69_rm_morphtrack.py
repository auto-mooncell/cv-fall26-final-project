"""Round 69 set R (no GPU): Morpheus collision clips - ball x positions along the ruler groove (difference from the
temporal median background) every 10 frames, to find the collision frame. Usage: python r69_rm_morphtrack.py"""
import sys
from pathlib import Path

import av
import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r44_survey as S  # noqa: E402

for cid, p in S.clips().items():
    if not cid.startswith("morph/collision"):
        continue
    with av.open(str(p)) as c:
        g = np.stack([f.to_ndarray(format="gray")[400:580].astype(np.int16) for f in c.decode(video=0)])
    bg = np.median(g[::5], 0)
    out = []
    for i in range(0, min(len(g), 420), 10):
        m = (np.abs(g[i] - bg) > 45).sum(0) >= 4
        xs = np.where(m)[0]
        bl, st, pv = [], None, None
        for x in xs:
            if st is None:
                st = pv = x
            elif x > pv + 3:
                if pv - st >= 5:
                    bl.append(f"{(st + pv) // 2}/{pv - st}")
                st = x
            pv = x
        if st is not None and pv - st >= 5:
            bl.append(f"{(st + pv) // 2}/{pv - st}")
        out.append(f"{i}:" + ",".join(bl))
    print(cid, len(g), " ".join(out), flush=True)
