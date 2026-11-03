"""Round 24: strips for inspection. Per item: rows real source | null (unedited, hist) | hist | frame; columns frames
t-4, t, t+6, t+12, t+24, t+36, t+48, last (24 fps). Out: runs/r24/strips/{id}.jpg. Usage: r24_strips.py [id ...]"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project/runs/r24")
spec = json.load(open(R / "items.json")); (R / "strips").mkdir(exist_ok=True)
want = sys.argv[1:]
W, H = 320, 180
def sm(x):
    return Image.fromarray(np.asarray(x)).resize((W, H))
for it in spec["items"]:
    if want and it["id"] not in want:
        continue
    src = np.load(R / "src24" / f"{it['clip']}.npy", mmap_mode="r"); T = len(src)
    t = int(round(it["t_e"] * 24 / 30))
    cols = [c for c in [t - 4, t, t + 6, t + 12, t + 24, t + 36, t + 48, T - 1] if 0 <= c < T]
    rows = [("real", [src[c] for c in cols])]
    for name, f in [("null", f"null__{it['clip']}__null_s42.npz"), ("hist", f"{it['id']}__hist_s42.npz"), ("frame", f"{it['id']}__frame_s42.npz")]:
        p = R / "gen" / f
        if p.exists():
            g = np.load(p)["gen"]; rows.append((name, [g[min(c, len(g) - 1)] for c in cols]))
    S = Image.new("RGB", (W * len(cols), (H + 14) * len(rows)), (15, 15, 15)); d = ImageDraw.Draw(S)
    for r, (name, frs) in enumerate(rows):
        for c, fr in enumerate(frs):
            S.paste(sm(fr), (W * c, (H + 14) * r + 14))
            d.text((W * c + 3, (H + 14) * r + 1), f"{name} f{cols[c]}" + (" (t)" if cols[c] == t else ""), fill=(255, 255, 0))
    S.save(R / "strips" / f"{it['id']}.jpg", quality=85)
    print(it["id"], [n for n, _ in rows])
