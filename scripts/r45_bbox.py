"""Round 45 placement aid: bbox of the largest changed component per frame inside a region of interest."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
R = Path("/path/to/project")
ROI = {"M1": (0, 0, 960, 544), "M3": (0, 0, 960, 544), "I1": (380, 300, 960, 544), "I2": (380, 200, 960, 544),
       "I4": (0, 0, 960, 544), "P2": (380, 0, 960, 544)}
for c, (x0, y0, x1, y1) in ROI.items():
    v = np.load(R / "runs/r44/edit" / c / "src.npy")
    bg = np.median(v[::3].astype(np.float32), 0)
    row = []
    for k in range(11, 96, 3):
        d = np.abs(v[k].astype(np.float32) - bg).mean(2)
        m = np.asarray(Image.fromarray((d > 30).astype(np.uint8) * 255).filter(ImageFilter.MinFilter(5))) > 0
        mm = np.zeros_like(m); mm[y0:y1, x0:x1] = m[y0:y1, x0:x1]
        lab, n = ndimage.label(mm)
        if n == 0:
            continue
        s = ndimage.sum(mm, lab, range(1, n + 1)); i = int(np.argmax(s)) + 1
        ys, xs = np.nonzero(lab == i)
        row.append(f"{k}:[{xs.min()},{ys.min()},{xs.max()},{ys.max()}]")
    print(c, " ".join(row), flush=True)
