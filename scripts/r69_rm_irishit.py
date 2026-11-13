"""Round 69 set R (no GPU): IRIS Hitting_cones - first frame the cone pyramid region changes (ball arrives / hit) and
the first frame the person's leg enters the left third. Usage: python r69_rm_irishit.py"""
import sys
from pathlib import Path

import av
import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r44_survey as S  # noqa: E402

for cid, p in S.clips().items():
    if not cid.startswith("iris/Hitting_cones/"):
        continue
    with av.open(str(p)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        g = np.stack([f.to_ndarray(format="gray", width=480, height=270).astype(np.int16) for f in c.decode(video=0)])
    a = g[0]
    pyr = np.abs(g[:, 62:175, 312:412] - a[62:175, 312:412]).mean((1, 2))
    top = np.abs(g[:, 62:100, 340:385] - a[62:100, 340:385]).mean((1, 2))  # pyramid apex (falls only when hit)
    t1 = int(np.argmax(pyr > 6)) if (pyr > 6).any() else None
    t2 = int(np.argmax(top > 12)) if (top > 12).any() else None
    print(cid, len(g), "pyr_change", t1, "apex_change", t2, flush=True)
