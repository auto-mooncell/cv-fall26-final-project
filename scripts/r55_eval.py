"""Round 55 scoring with the official PCVE-RigidBench harness.
  root     runs/r55/eval_root: symlinks to the full benchmark (manifest, scenes, thumbnails, splits) and predictions/
           {h3_S, h3_L}/videos/<scene>/<case_id>.mp4 from the H3 npz (96 frames, 360x640 -> 1280x720, 24 fps), plus
           no_edit (the source clip, the harness control)
  (then, in the PCVE eval env: scripts/run_pcve_eval.py --benchmark-root runs/r55/eval_root --precompute-tracks
   --no-pred-tracks; and per baseline --baseline X --physics-only)
  summary  per baseline: PES overall and by edit kind from predictions/<b>/metrics.json, next to the published numbers"""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
B = R / "data/benchmarks/PCVE-RigidBench-full"
ER = R / "runs/r55/eval_root"
PUB = {"VideoPhysEdit": (0.376, 0.032, 0.633, 0.318), "MiniMax H3 (API)": (-0.096, -0.521, 0.383, -0.219),
       "VACE": (-0.042, -0.007, -0.001, -0.058), "Ditto": (-0.120, -0.157, -0.041, -0.144),
       "Seedance 2.5": (-0.087, -0.145, 0.290, -0.205), "VOID": (None, None, 0.394, None)}


def root():
    import av
    from PIL import Image
    ER.mkdir(parents=True, exist_ok=True)
    for name in ("benchmark_manifest.json", "scenes", "thumbnails", "splits"):
        dst = ER / name
        if not dst.exists() and (B / name).exists():
            os.symlink(B / name, dst)
    m = json.load(open(B / "benchmark_manifest.json"))
    for e in m["edits"]:
        i = f"{e['scene']}__{e['case_id']}"
        ne = ER / "predictions/no_edit/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if not ne.exists():
            ne.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(B / e["source_video"], ne)
        for arm in ("S", "L"):
            p = R / f"runs/r55/h3_{arm}" / f"{i}__f1_s42.npz"
            dst = ER / f"predictions/h3_{arm}/videos" / e["scene"] / f"{e['case_id']}.mp4"
            if not p.exists() or dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            g = np.load(p)["gen"]
            with av.open(str(dst), "w") as c:
                st = c.add_stream("libx264", rate=24)
                st.width, st.height, st.pix_fmt = 1280, 720, "yuv420p"
                st.options = {"crf": "18"}
                for f in g[:96]:
                    for pk in st.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                        c.mux(pk)
                for pk in st.encode():
                    c.mux(pk)
    for b in ("no_edit", "h3_S", "h3_L"):
        print(b, len(list((ER / "predictions" / b / "videos").rglob("*.mp4"))), flush=True)


def summary():
    rows = {}
    for b in ("no_edit", "h3_S", "h3_L"):
        p = ER / "predictions" / b / "metrics.json"
        if not p.exists():
            continue
        m = json.load(open(p))
        agg = m.get("aggregate", m)
        rows[b] = agg
        print(b, json.dumps({k: agg.get(k) for k in ("overall", "by_edit_kind")}, default=str)[:600])
    print("published (overall, Add, Delete, Set):", PUB)
    json.dump(rows, open(R / "runs/r55/summary.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    {"root": root, "summary": summary}[sys.argv[1]]()
