"""round 25e strips: rows = source / hist (25b) / f3 s42 / f3 s2 / f4 s42, 7 frames from t_e; missing arm = grey row"""
from pathlib import Path
import av, numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project")
INP, OUT = R / "runs/e2e_real_inputs_pf3", R / "runs/r25/h3real19"
w, h = 320, 180
def read(p):
    with av.open(str(p)) as c:
        return np.stack([np.asarray(f.to_image().resize((w, h))) for f in c.decode(video=0)])
def gen(f):
    return np.stack([np.asarray(Image.fromarray(x).resize((w, h))) for x in np.load(f)["gen"]]) if f.exists() else None
(OUT / "insp_e").mkdir(exist_ok=True)
for p in sorted({f.name.split("__f4")[0] for f in OUT.glob("*__f4_s42.npz")}):
    arms = {a: OUT / f"{p}__{a}.npz" for a in ("hist_s42", "f3_s42", "f3_s2", "f4_s42")}
    dst = OUT / "insp_e" / f"{p}.jpg"
    if dst.exists() and all(v.exists() for v in arms.values()) and dst.stat().st_mtime > max(v.stat().st_mtime for v in arms.values()):
        continue
    te = int(np.load(arms["hist_s42"])["t_e"])
    ts = [te, te + 8, te + 16, te + 28, te + 40, te + 60, 95]
    rows = [("src", read(INP / p / "src.mp4"))] + [(a, gen(f)) for a, f in arms.items()]
    im = np.full((h * 5, w * 7, 3), 60, np.uint8)
    for r, (name, v) in enumerate(rows):
        if v is not None:
            im[r * h:(r + 1) * h] = np.concatenate([v[min(t, len(v) - 1)] for t in ts], 1)
    im = Image.fromarray(im); dr = ImageDraw.Draw(im)
    for r, (name, _) in enumerate(rows):
        dr.text((4, r * h + 4), f"{name}  {p if r == 0 else ''}  t={ts if r == 0 else ''}", fill=(255, 255, 0))
    im.save(dst, quality=85); print(p, flush=True)
