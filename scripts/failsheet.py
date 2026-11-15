"""Failure sheets with every H3 input: per case rows = source | condition (none.mp4, pinned outside the region) | proxy
(src.mp4, injected inside the region at sigma 0.85) | output (region box drawn) | target (GT or VOID), at 5 frames, and a
text panel (prompt H3 receives + the VLM plan). usage: failsheet.py OUTDIR spec.json"""
import json
import sys
import textwrap
from pathlib import Path

import av
import cv2
import numpy as np

R = Path("/path/to/project")
TS = (0, 20, 40, 60, 90)


def vid(p):
    p = Path(p)
    if p.suffix == ".npz":
        z = np.load(p)
        v = z["gen"] if "gen" in z.files else z["v"]
    elif p.suffix == ".npy":
        v = np.load(p)
    else:
        with av.open(str(p)) as c:
            v = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    return [cv2.resize(np.asarray(f), (384, 216)) for f in v]


def zone_box(zf, t):
    if not zf or not Path(zf).exists():
        return None
    z = np.unpackbits(np.load(zf)["zone"])[:96 * 360 * 640].reshape(96, 360, 640)
    if not z[t].any():
        return None
    ys, xs = np.nonzero(z[t])
    return [int(xs.min() * 0.6), int(ys.min() * 0.6), int(xs.max() * 0.6), int(ys.max() * 0.6)]


def main(out, spec):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for case in json.load(open(spec)):
        rows = []
        for label, p in case["rows"]:
            if p is None or not (R / p).exists():
                continue
            v = vid(R / p)
            tiles = []
            for t in TS:
                f = v[min(t, len(v) - 1)].copy()
                if label.startswith("OURS"):
                    b = zone_box(R / case["zone"] if case.get("zone") else None, min(t, 95))
                    if b:
                        cv2.rectangle(f, (b[0], b[1]), (b[2], b[3]), (255, 255, 0), 2)
                cv2.putText(f, f"t{t}", (330, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                tiles.append(f)
            row = np.concatenate(tiles, 1)
            bar = np.zeros((26, row.shape[1], 3), np.uint8)
            cv2.putText(bar, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            rows.append(np.concatenate([bar, row], 0))
        lines = []
        for para in case["text"]:
            lines += textwrap.wrap(para, 175) + [""]
        panel = np.full((22 * len(lines) + 10, rows[0].shape[1], 3), 25, np.uint8)
        for k, ln in enumerate(lines):
            cv2.putText(panel, ln, (6, 20 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        title = np.zeros((34, rows[0].shape[1], 3), np.uint8)
        cv2.putText(title, case["title"], (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        img = np.concatenate([title] + rows + [panel], 0)
        cv2.imwrite(str(out / f"{case['name']}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
        print("sheet", case["name"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
