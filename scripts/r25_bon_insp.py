"""round 25g strips: per PIQ real19 pair, rows = source / f3 seeds 42, 2, 3..8 (missing = grey); 9 frames from t_e.
Labelled per seed by eye before the selector output is looked at."""
from pathlib import Path
import av, numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project")
INP, OUT = R / "runs/e2e_real_inputs_pf3", R / "runs/r25/h3real19"
w, h = 256, 144
SEEDS = [42, 2, 3, 4, 5, 6, 7, 8]
def read(p):
    with av.open(str(p)) as c:
        return np.stack([np.asarray(f.to_image().resize((w, h))) for f in c.decode(video=0)])
def gen(f):
    return np.stack([np.asarray(Image.fromarray(x).resize((w, h))) for x in np.load(f)["gen"]]) if f.exists() else None
(OUT / "insp_g").mkdir(exist_ok=True)
for d in sorted(INP.iterdir()):
    p = d.name
    if not p.startswith("piq_"):
        continue
    arms = {f"s{s}": OUT / f"{p}__f3_s{s}.npz" for s in SEEDS}
    import json
    te = json.load(open(d / "meta.json"))["t_e"]
    ts = [te, te + 6, te + 12, te + 18, te + 24, te + 32, te + 44, te + 60, 95]
    rows = [("src", read(d / "src.mp4"))] + [(a, gen(f)) for a, f in arms.items()]
    im = np.full((h * len(rows), w * len(ts), 3), 60, np.uint8)
    for r, (name, v) in enumerate(rows):
        if v is not None:
            im[r * h:(r + 1) * h] = np.concatenate([v[min(t, len(v) - 1)] for t in ts], 1)
    im = Image.fromarray(im); dr = ImageDraw.Draw(im)
    for r, (name, _) in enumerate(rows):
        dr.rectangle([0, r * h, 60 if r else 520, r * h + 14], fill=(0, 0, 0))
        dr.text((3, r * h + 2), f"{name}  {p + '  t=' + str(ts) if r == 0 else ''}", fill=(255, 255, 0))
    im.save(OUT / "insp_g" / f"{p}.jpg", quality=85); print(p, flush=True)
