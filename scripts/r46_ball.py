"""Round 46 placement aid: ball bbox per window frame by double frame differencing (moves between k-1, k, k+1)."""
import numpy as np
from pathlib import Path
from scipy import ndimage
O = Path("/path/to/project/runs/r46/src")
for sc in ["BN", "BD", "RF", "RR"]:
    v = np.load(O / sc / "src.npy").astype(np.int16)
    out = []
    for k in [11, 14, 17, 20, 23, 26, 29, 32, 38, 44]:
        a = np.abs(v[k] - v[k - 1]).mean(2) > 20
        b = np.abs(v[k + 1] - v[k]).mean(2) > 20
        m = ndimage.binary_opening(a & b, iterations=1)
        lab, n = ndimage.label(m)
        if n == 0:
            out.append((k, None)); continue
        sz = ndimage.sum(m, lab, range(1, n + 1))
        i = int(np.argmax(sz)) + 1
        ys, xs = np.nonzero(lab == i)
        out.append((k, [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), int(sz[i - 1])]))
    print(sc, out)
