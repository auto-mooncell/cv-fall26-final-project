"""Export the OpenVE blind-set videos for OpenVE's official judge (eval_openve_gemini.py: Gemini 2.5 Pro, source video +
edited video, the category rubric). Same frames as the blind sheets (r99_sheets.video): SRC, Kiwi-Edit (K) and ours
(the category's arm), at the source fps, H.264. -> runs/r99/official/<vid>/{SRC,K,OURS}.mp4 + meta.json
usage: R52_RUN=runs/r99 python export_openve.py"""
import json, sys
from fractions import Fraction
from pathlib import Path
import av, numpy as np
sys.path.insert(0, "scripts")
import r52_common as C
import r99_sheets as S

OFFICIAL = ("global_style", "local_change", "background_change", "local_remove", "local_add")
out = C.O / "official"
its = C.items()
n = 0
for vid, it in sorted(its.items()):
    if it["cat"] not in OFFICIAL:
        continue
    ours = [a for a in S.arms(it["cat"]) if a not in ("K", "SRC")][0]
    d = out / vid
    d.mkdir(parents=True, exist_ok=True)
    for lab, arm in (("SRC", "SRC"), ("K", "K"), ("OURS", ours)):
        p = d / f"{lab}.mp4"
        if p.exists():
            continue
        v = S.video(vid, arm)
        h, w = v.shape[1] // 2 * 2, v.shape[2] // 2 * 2
        with av.open(str(p), "w") as c:
            st = c.add_stream("libx264", rate=Fraction(it["fps"]).limit_denominator(1001))
            st.width, st.height, st.pix_fmt = w, h, "yuv420p"
            st.options = {"crf": "18"}
            for f in v:
                for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:h, :w]), format="rgb24")):
                    c.mux(pk)
            for pk in st.encode():
                c.mux(pk)
    json.dump({"vid": vid, "cat": it["cat"], "prompt": it["prompt"], "ours_arm": ours, "fps": it["fps"]}, open(d / "meta.json", "w"))
    n += 1
print("exported", n)
