"""Failure VIDEOS from the failure-sheet spec: 3 x 2 grid of 640x360 panels (source | condition | proxy / ours with the
region box | target | text: instruction, prompt, plan), 96 frames at 12 fps. usage: failvid.py OUTDIR spec.json"""
import json
import sys
import textwrap
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import failsheet as F  # noqa: E402

R = F.R
PW, PH = 640, 360


def load(p):
    p = Path(p)
    if p.suffix == ".npz":
        z = np.load(p)
        v = z["gen"] if "gen" in z.files else z["v"]
    elif p.suffix == ".npy":
        v = np.load(p)
    else:
        with av.open(str(p)) as c:
            v = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    return [cv2.resize(np.asarray(f), (PW, PH)) for f in v]


def main(out, spec):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for case in json.load(open(spec)):
        panels = []
        for label, p in case["rows"]:
            if p is None or not (R / p).exists():
                continue
            panels.append((label, load(R / p), label.startswith("OURS")))
        z = None
        if case.get("zone") and (R / case["zone"]).exists():
            z = np.unpackbits(np.load(R / case["zone"])["zone"])[:96 * 360 * 640].reshape(96, 360, 640)
        lines = []
        for para in case["text"]:
            lines += textwrap.wrap(para, 78) + [""]
        txt = np.full((PH, PW, 3), 25, np.uint8)
        for k, ln in enumerate(lines[:22]):
            cv2.putText(txt, ln, (6, 16 + 15.5 * k if False else 16 + 15 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1)
        while len(panels) < 5:
            panels.append(("", [np.zeros((PH, PW, 3), np.uint8)] * 96, False))
        with av.open(str(out / f"{case['name']}.mp4"), "w") as c:
            s = c.add_stream("libx264", rate=12)
            s.width, s.height, s.pix_fmt = 3 * PW, 2 * PH + 40, "yuv420p"
            s.options = {"crf": "24"}
            for t in range(96):
                tiles = []
                for label, v, ours in panels[:5]:
                    f = v[min(t, len(v) - 1)].copy()
                    if ours and z is not None and z[t].any():
                        ys, xs = np.nonzero(z[t])
                        cv2.rectangle(f, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (255, 255, 0), 2)
                    cv2.rectangle(f, (0, 0), (PW, 22), (0, 0, 0), -1)
                    cv2.putText(f, label[:80], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
                    tiles.append(f)
                tiles.append(txt)
                grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:6], 1)], 0)
                bar = np.zeros((40, 3 * PW, 3), np.uint8)
                cv2.putText(bar, f"{case['title']}   frame {t}", (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                for pk in s.encode(av.VideoFrame.from_ndarray(np.concatenate([bar, grid], 0), format="rgb24")):
                    c.mux(pk)
            for pk in s.encode():
                c.mux(pk)
        print("video", case["name"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
