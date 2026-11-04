"""strips: per finished pair, row 1 = source, row 2 = none (insertion pasted, frozen input), row 3 = H3 gen; 7 frames from t_e"""
import json, sys
from pathlib import Path
import av, numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project")
INP, OUT = R / "runs/e2e_real_inputs_pf3", R / "runs/r25/h3real19"
def read(p, w, h):
    with av.open(str(p)) as c:
        return np.stack([np.asarray(f.to_image().resize((w, h))) for f in c.decode(video=0)])
w, h = 320, 180
for f in sorted(OUT.glob("*__hist_s42.npz")):
    p = f.name.split("__hist")[0]
    if (OUT / "insp" / f"{p}.jpg").exists(): continue
    d = np.load(f); te = int(d["t_e"])
    gen = np.stack([np.asarray(Image.fromarray(x).resize((w, h))) for x in d["gen"]])
    src = read(INP / p / "src.mp4", w, h); none = read(INP / p / "none.mp4", w, h)
    ts = [te, te + 8, te + 16, te + 28, te + 40, te + 60, 95]
    rows = []
    for name, v in (("src", src), ("H3", gen)):
        rows.append(np.concatenate([v[min(t, len(v) - 1)] for t in ts], 1))
    im = Image.fromarray(np.concatenate(rows, 0)); dr = ImageDraw.Draw(im)
    dr.text((4, 4), f"{p} src   t={ts}", fill=(255, 255, 0)); dr.text((4, h + 4), "H3", fill=(255, 255, 0))
    (OUT / "insp").mkdir(exist_ok=True); im.save(OUT / "insp" / f"{p}.jpg", quality=85); print(p)
