"""Round 49 placement aid (no GPU): per window, frame 11 with a 40 px grid and the original movers' trail (moving-pixel
mask |frame - window median| > 30, components >= 60 px; bottom-centre of each component every 4th frame, labelled with k)
-> runs/r49/path_<item>.jpg"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
R = Path("/path/to/project")
O = R / "runs/r49"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402
for d in sorted((O / "src").iterdir()):
    it = d.name
    if sys.argv[1:] and it not in sys.argv[1:]:
        continue
    v = R37.read(d / "src.mp4")
    bg = np.median(v[::2].astype(np.float32), 0)
    im = Image.fromarray(v[11]).convert("RGB")
    dr = ImageDraw.Draw(im)
    for x in range(0, 960, 40):
        dr.line([(x, 0), (x, 543)], fill=(255, 255, 255) if x % 200 == 0 else (120, 120, 120), width=1)
        dr.text((x + 2, 2), str(x), fill=(255, 255, 0))
    for y in range(0, 544, 40):
        dr.line([(0, y), (959, y)], fill=(255, 255, 255) if y % 200 == 0 else (120, 120, 120), width=1)
        dr.text((2, y + 2), str(y), fill=(255, 255, 0))
    for k in range(12, 96, 4):
        mv = np.abs(v[k].astype(np.float32) - bg).mean(2) > 30
        lab, n = ndimage.label(mv)
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            if len(ys) < 60:
                continue
            cx, by = int(xs.mean()), int(ys.max())
            dr.ellipse([cx - 4, by - 4, cx + 4, by + 4], outline=(255, 0, 255), width=2)
            dr.text((cx + 5, by - 6), str(k), fill=(255, 0, 255))
    im.save(O / f"path_{it}.jpg", quality=88)
    print("path", it, flush=True)
