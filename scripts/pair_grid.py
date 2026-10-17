"""Grid for one generated pair: rows source / cond (naive paste) / target, columns = 5 time points."""
import json
import sys

import cv2
import numpy as np

d = np.load(sys.argv[1])
meta = json.loads(bytes(d["meta"]).decode())
t_e = int(d["t_e"])
ts = sorted({0, t_e, min(t_e + 8, 48), min(t_e + 20, 48), 48})
rows = []
for name in ("source", "cond", "target"):
    row = np.hstack([d[name][t] for t in ts])
    cv2.putText(row, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    rows.append(row)
img = np.ascontiguousarray(np.vstack(rows)[..., ::-1])
cv2.putText(img, f"{meta['kind']} t_e={t_e} effect={meta['effect_m']:.2f}m frames={ts}", (6, img.shape[0] - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
cv2.imwrite(sys.argv[2], img, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(sys.argv[2])
