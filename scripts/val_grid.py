"""Grid for a validation sample: rows cond (naive paste) / generated (LoRA) / target, 5 time points."""
import json
import sys

import cv2
import imageio.v3 as iio
import numpy as np

pair, gen_mp4, out = sys.argv[1:4]
d = np.load(pair)
t_e = int(d["t_e"])
meta = json.loads(bytes(d["meta"]).decode())
gen = np.stack(list(iio.imiter(gen_mp4)))
ts = sorted({t_e, min(t_e + 8, 48), min(t_e + 16, 48), min(t_e + 28, 48), 48})
rows = []
for name, vid in (("cond", d["cond"]), ("LoRA gen", gen), ("target", d["target"])):
    row = np.hstack([cv2.resize(vid[t], (320, 181)) for t in ts])
    rows.append(row)
img = np.ascontiguousarray(np.vstack(rows)[..., ::-1])
for i, name in enumerate(("cond (naive paste)", "LoRA generated", "target")):
    cv2.putText(img, name, (6, 18 + i * 181), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
cv2.putText(img, f"{meta['kind']} t_e={t_e} frames={ts}", (6, img.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(out)
