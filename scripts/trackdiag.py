"""trackdiag.py CASE KIND OUT.jpg : source frames with each source track mask (colour) and uv (dot), plus area per frame."""
import sys, numpy as np, cv2
sys.path.insert(0, "scripts")
import r95, r66
from pathlib import Path

i, kind, outp = sys.argv[1], sys.argv[2], sys.argv[3]
case, tgt = r95.load_case(i, kind)
st = case["src_raw"]
BM = Path("third_party/PCVE-RigidBench") if not hasattr(r95, "BM") else r95.BM
import r104
src, _ = r66.read(r104.BM / case["e"]["source_video"])
T = min(len(src), 96)
cols = [(255, 0, 0), (0, 120, 255), (0, 255, 0), (255, 0, 255), (255, 255, 0)]
names = list(st)
print("tracks:", names, "t_e", case["t_e"])
for n in names:
    a = np.asarray(st[n]["area"][:T])
    uv = np.asarray(st[n]["uv"][:T], float)
    print(n, "area>0 frames", int((a > 0).sum()), "first/last", np.nonzero(a > 0)[0][[0, -1]] if (a > 0).any() else None,
          "uv every 12:", [tuple(np.round(uv[t]).astype(int)) if np.isfinite(uv[t]).all() else None for t in range(0, T, 12)])
cells = []
for t in np.linspace(0, T - 1, 8).round().astype(int):
    f = cv2.resize(src[t], (1280, 720)).copy()
    for j, n in enumerate(names):
        m = cv2.resize(np.asarray(st[n]["mask"][t]).astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST) > 0
        f[m] = (0.5 * f[m] + 0.5 * np.array(cols[j % 5])).astype(np.uint8)
        uv = np.asarray(st[n]["uv"][t], float)
        if np.isfinite(uv).all():
            cv2.circle(f, (int(uv[0]), int(uv[1])), 10, cols[j % 5], 3)
    cv2.putText(f, str(t), (10, 40), 0, 1.2, (255, 255, 0), 3)
    cells.append(cv2.resize(f, (480, 270)))
img = np.concatenate([np.concatenate(cells[:4], 1), np.concatenate(cells[4:], 1)], 0)
cv2.imwrite(outp, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
