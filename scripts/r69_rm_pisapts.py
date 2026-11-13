"""Round 69 set R (no GPU): PisaBench pre-filter. For every annotated object point (clip_info.json, object 0 = mover
usually), the change of a small patch between early and late frames, -> runs/r69/rm/survey/pisa_pts.json.
A resting object whose patch changes was hit / landed on; one that stays the same is a null candidate.
Usage (venv cosmos25): python r69_rm_pisapts.py"""
import json
from pathlib import Path

import av
import numpy as np

R = Path("/path/to/project")
O = R / "runs/r69/rm/survey"
USED = {"0020", "0021", "0023", "0040", "0130", "0137", "0141"}
S = 4  # decode at 1/4


def main():
    out = {}
    for d in sorted((R / "data/pisabench_real/real").iterdir()):
        if d.name in USED or not (d / "movie.mp4").exists():
            continue
        info = json.load(open(d / "clip_info.json"))
        with av.open(str(d / "movie.mp4")) as c:
            st = c.streams.video[0]
            st.thread_type = "AUTO"
            w, h = st.codec_context.width, st.codec_context.height
            fr = []
            for i, f in enumerate(c.decode(video=0)):
                if i > 160:
                    break
                fr.append(f.to_ndarray(format="rgb24", width=w // S, height=h // S).astype(np.int16))
        n = len(fr)
        a, b = fr[0], fr[min(n - 1, 150)]
        res = []
        for k, p in enumerate(info["points"]):
            if not p["positive"]:
                continue
            x, y = p["positive"][0]
            x, y = int(x / S), int(y / S)
            ya, yb, xa, xb = max(0, y - 6), y + 7, max(0, x - 6), x + 7
            ch = float(np.abs(a[ya:yb, xa:xb] - b[ya:yb, xa:xb]).mean())
            # max change over time (passes over) at this patch
            mx = max(float(np.abs(fr[t][ya:yb, xa:xb] - a[ya:yb, xa:xb]).mean()) for t in range(0, n, 3))
            res.append([k, p["positive"][0][0], p["positive"][0][1], round(ch, 1), round(mx, 1)])
        out[d.name] = {"prompt": info["prompt"], "wh": [w, h], "n": n, "pts": res}
        print(d.name, info["prompt"], [(r[0], r[3], r[4]) for r in res], flush=True)
    json.dump(out, open(O / "pisa_pts.json", "w"))


if __name__ == "__main__":
    main()
