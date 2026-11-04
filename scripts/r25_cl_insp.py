"""round 25h strips: per contact-line pair, rows = src / physics / none (input) / old-placement H3 hist (round 24) /
H3 f3 s42 / H3 f3 s2 (contact-line box), 9 frames from t_e."""
import json
from pathlib import Path
import av, numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project")
I, G = R / "runs/r25/inputs3", R / "runs/r25/h3real19"
w, h = 256, 144
OLD = {"piq_ball_hits_duck_center": "duck_add", "piq_ball_ramp_center": "ramp_add", "piq_ball_train_center": "train_add"}
def read(p):
    with av.open(str(p)) as c:
        return np.stack([np.asarray(f.to_image().resize((w, h))) for f in c.decode(video=0)])
def gen(f):
    return np.stack([np.asarray(Image.fromarray(x).resize((w, h))) for x in np.load(f)["gen"]]) if f.exists() else None
(R / "runs/r25/insp_cl").mkdir(exist_ok=True)
for d in sorted(I.iterdir()):
    p = d.name; te = json.load(open(d / "meta.json"))["t_e"]
    ts = [te, te + 6, te + 12, te + 18, te + 24, te + 32, te + 44, te + 60, 95]
    old = R / "runs/r24/gen" / f"{OLD[p.split('__')[0]]}__hist_s42.npz"
    rows = [("src", read(d / "src.mp4")), ("physics", read(d / "physics.mp4")), ("input", read(d / "none.mp4")),
            ("H3 r24 old box", gen(old)), ("H3 f3 s42", gen(G / f"{p}__f3_s42.npz")), ("H3 f3 s2", gen(G / f"{p}__f3_s2.npz"))]
    im = np.full((h * len(rows), w * len(ts), 3), 60, np.uint8)
    for r, (n, v) in enumerate(rows):
        if v is not None:
            im[r * h:(r + 1) * h] = np.concatenate([v[min(t, len(v) - 1)] for t in ts], 1)
    im = Image.fromarray(im); dr = ImageDraw.Draw(im)
    for r, (n, _) in enumerate(rows):
        dr.rectangle([0, r * h, 120 if r else 560, r * h + 14], fill=(0, 0, 0))
        dr.text((3, r * h + 2), n + (f"  {p}  t={ts}" if r == 0 else ""), fill=(255, 255, 0))
    im.save(R / "runs/r25/insp_cl" / f"{p}.jpg", quality=85); print(p, flush=True)
