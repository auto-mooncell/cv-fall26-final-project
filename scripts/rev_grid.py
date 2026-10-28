"""Inspection sheet for reverse pairs (scripts/gen_reverse_pairs.py): per pair one block of rows source / cond /
target at 6 time points (0, t_e, t_e+3, t_e+8, t_e+16, last; 12 fps), titled with clip, mover -> object, zone coverage.
usage: python scripts/rev_grid.py OUT.jpg PAIR.npz [PAIR.npz ...]   (blocks stacked vertically, half size)"""
import json
import sys

import cv2
import numpy as np

blocks = []
for f in sys.argv[2:]:
    d = np.load(f)
    meta = json.loads(bytes(d["meta"]).decode())
    t_e = int(d["t_e"])
    n = len(d["source"])
    ts = sorted({0, t_e, min(t_e + 3, n - 1), min(t_e + 8, n - 1), min(t_e + 16, n - 1), n - 1})
    rows = []
    for name in ("source", "cond", "target"):
        row = np.hstack([d[name][t] for t in ts])
        cv2.putText(row, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        rows.append(row)
    b = np.vstack(rows)
    title = np.zeros((26, b.shape[1], 3), np.uint8)
    cv2.putText(title, f"{f.rsplit('/', 1)[-1]}  {meta.get('mover')} -> {meta.get('object')}  cov {meta.get('zone_cov')}  t_e {t_e}  frames {ts}",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    blocks.append(np.vstack([title, b]))
img = np.ascontiguousarray(np.vstack(blocks)[..., ::-1])
img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
cv2.imwrite(sys.argv[1], img, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(sys.argv[1], img.shape)
