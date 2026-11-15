"""Side-by-side failure videos: source | ours (ARM) | GT edited, PES of ours (3-seed mean if present) in the label.
usage: fail_vids.py ARM OUTDIR id1,id2,...   (ids scene__case; ARM e.g. V92_s42)"""
import csv
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np

R = Path("/path/to/project")
BM = R / "data/benchmarks/PCVE-RigidBench-full"
arm, out, ids = sys.argv[1], Path(sys.argv[2]), sys.argv[3].split(",")
out.mkdir(parents=True, exist_ok=True)
man = {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(BM / "benchmark_manifest.json"))["edits"]}
base = arm.rsplit("_s", 1)[0]
pes = {}
for s in ("_s42", "_s2", "_s3", ""):
    f = R / f"runs/r55/eval_root/predictions/s2_{base}{s}/metrics.csv"
    if f.exists():
        for r in csv.DictReader(open(f)):
            if r["pes"]:
                pes.setdefault(f"{r['scene']}__{r['case_id']}", []).append(float(r["pes"]))


def read(p, n=96):
    with av.open(str(p)) as c:
        fr = [cv2.resize(f.to_ndarray(format="rgb24"), (640, 360)) for f in c.decode(video=0)]
    return (fr + [fr[-1]] * n)[:n]


for i in ids:
    e = man[i]
    ours = R / f"runs/r55/eval_root/predictions/s2_{arm}/videos/{e['scene']}/{e['case_id']}.mp4"
    cols = [("source", read(BM / e["source_video"])), (f"ours {base}", read(ours)), ("ground truth", read(BM / e["edited_video"]))]
    p = np.mean(pes.get(i, [np.nan]))
    instr = e["prompts"]["quantitative"]["en"]
    with av.open(str(out / f"{i}.mp4"), "w") as c:
        s = c.add_stream("libx264", rate=12)
        s.width, s.height, s.pix_fmt = 1920, 440, "yuv420p"
        s.options = {"crf": "26"}
        for t in range(96):
            canvas = np.zeros((440, 1920, 3), np.uint8)
            for k, (name, fr) in enumerate(cols):
                canvas[40:400, 640 * k:640 * (k + 1)] = fr[t]
                cv2.putText(canvas, name, (640 * k + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
            cv2.putText(canvas, f"{i}   PES(ours)={p:+.2f}   frame {t}", (10, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(canvas, instr[:70], (1100, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            for pk in s.encode(av.VideoFrame.from_ndarray(canvas, format="rgb24")):
                c.mux(pk)
        for pk in s.encode():
            c.mux(pk)
    print(i, round(float(p), 2), flush=True)
