"""Round 23 B6b: where a warped paste should lose: things crossing the zone boundary. For each frame >= t_e + 5, a band of +-3 px around the
zone boundary (frame coordinates): seam = mean over the band of max(|grad gen| - |grad target|, 0), i.e. edges the output has at the boundary
that the filmed clip does not. crossing = fraction of those frames where the filmed clip differs from the warped state over > 10 % of the band
(a hand or object is passing). Arms: gen clips from runs/b6/videos/NAME, warped, fixed, hold; target gives 0 by construction.
Usage: seam_moving.py NAME OUT_JSON"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path("/path/to/project")
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import state_score as SC  # noqa: E402
from eval_state_moving import jpg, to_frame  # noqa: E402


def grad(f):
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))


name, out = sys.argv[1], Path(sys.argv[2])
rows = []
K = np.ones((7, 7), np.uint8)
for f in sorted((R / "data/pairs_state/moving").glob("pair_*.npz")):
    v = R / "runs/b6/videos" / name / f"{f.stem}.npz"
    if not v.exists():
        continue
    d = np.load(f)
    T = SC.dec_video(d["tgt"], d["off"])
    z = np.load(v)
    G = SC.dec_video(z["gen"], z["off"])
    te, zone, Hs = int(d["t_e"]), d["zone"], d["H"]
    Pl, Q = jpg(d["plate"]), jpg(d["endst"])
    arms = {"gen": [], "warped": [], "hold": []}
    cross = []
    for t in range(te + 5, len(T)):
        zk = to_frame(zone.astype(np.uint8) * 255, Hs[t], True) > 127
        band = cv2.dilate(zk.astype(np.uint8), K).astype(bool) & ~cv2.erode(zk.astype(np.uint8), K).astype(bool)
        if band.sum() < 50:
            continue
        qk, pk = to_frame(Q, Hs[t]), to_frame(Pl, Hs[t])
        w = T[t].copy()
        w[zk] = qk[zk]
        h = T[t].copy()
        h[zk] = pk[zk]
        gt = grad(T[t])
        for a, im in (("gen", G[t]), ("warped", w), ("hold", h)):
            arms[a].append(float(np.maximum(grad(im) - gt, 0)[band].mean()))
        cross.append(float((np.abs(T[t].astype(np.float32) - qk).max(-1) > 40)[band].mean() > 0.10))
    r = {a: float(np.mean(x)) for a, x in arms.items() if x}
    r.update(pair=f.stem, crossing=float(np.mean(cross)) if cross else 0.0)
    rows.append(r)
    print(f.stem, {k: round(x, 1) for k, x in r.items() if k != "pair"}, flush=True)
out.write_text(json.dumps(rows, indent=0))
