"""round 25e: does the inserted object move? per pair x arm: centroid shift (px, 640x360) and IoU of insert-coloured
pixels near the insert vs the pasted footprint, at t_e+16 / +40 / last frame."""
import json, sys
from pathlib import Path
import av, numpy as np
R = Path("/path/to/project")
INP, OUT = R / "runs/e2e_real_inputs_pf3", R / "runs/r25/h3real19"
def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
arms = sys.argv[1].split(",") if len(sys.argv) > 1 else ["hist_s42", "f3_s42", "f3_s2", "f4_s42"]
for p in sorted({f.name.split("__f3_s42")[0] for f in OUT.glob("*__f3_s42.npz")}):
    none, src = read(INP / p / "none.mp4"), read(INP / p / "src.mp4")
    te = json.load(open(INP / p / "meta.json"))["t_e"]
    m = np.abs(none[te].astype(int) - src[te].astype(int)).max(-1) > 30
    col = none[te][m].astype(float).mean(0)
    from PIL import Image
    m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((640, 360), Image.NEAREST)) > 127
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = max(ys.min() - 40, 0), ys.max() + 40, max(xs.min() - 40, 0), xs.max() + 40
    cy, cx = ys.mean(), xs.mean()
    row = [p.replace("piq_", "")[:24].ljust(24), f"n={m.sum():5d}"]
    for a in arms:
        f = OUT / f"{p}__{a}.npz"
        if not f.exists(): row.append(f"{a}: -"); continue
        g = np.load(f)["gen"]; g = g if g.shape[1:3] == m.shape else None
        if g is None: row.append(f"{a}: shape"); continue
        s = []
        for t in (te + 16, te + 40, len(g) - 1):
            w = np.zeros_like(m); w[y0:y1, x0:x1] = True
            c = (np.linalg.norm(g[t].astype(float) - col, axis=-1) < 45) & w
            if c.sum() < 20: s.append("gone"); continue
            yy, xx = np.nonzero(c); iou = (c & m).sum() / (c | m).sum()
            s.append(f"{np.hypot(yy.mean() - cy, xx.mean() - cx):4.1f}/{iou:.2f}")
        row.append(f"{a}: " + " ".join(s))
    print(" | ".join(row), flush=True)
