"""Round 77: fix the DELETE condition video. In rounds 55c-60 the pinned condition video (none.mp4) of a delete held the
edited first frames and then the SOURCE, target included; tokens outside the edit region are pinned to it, so the deleted
object came back wherever its source footprint left the region (twin_ramp G85: frames 12-32), and a delete with no region
was the source. Fix: the condition video of every DELETE is round 75's R0 (source with the instruction-resolved target
removed by MiniMax-Remover from the edit frame on). Everything else as QZ85 / G85 (same inject, region, prompt, seed).
  prep        -> runs/r77/inputs_QZr/<id>, runs/r77/inputs_Gr/<id> (none.mp4 = R0 at 960x544; other files linked)
  root ARM    -> runs/r55/eval_root/predictions/s2_<ARM>/videos (ARM in QZ85r, G85r)"""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
BM = R / "data/benchmarks/PCVE-RigidBench-full"
ER = R / "runs/r55/eval_root"
O = R / "runs/r77"
SRC = {"QZr": R / "runs/r60/inputs_QZ", "Gr": R / "runs/r55d/inputs_G"}


def deletes():
    return {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(BM / "benchmark_manifest.json"))["edits"] if e["edit_kind"] == "DELETE"}


def prep():
    import r66
    n = 0
    for i, e in deletes().items():
        r0 = ER / "predictions/r75_R0/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if not r0.exists():
            print(i, "no R0", flush=True)
            continue
        v, fps = r66.read(r0)
        small = r66.rs(v[:96], 960, 544)
        for arm, src in SRC.items():
            d = src / i
            if not (d / "src.mp4").exists():
                print(i, arm, "no inputs", flush=True)
                continue
            o = O / f"inputs_{arm}" / i
            o.mkdir(parents=True, exist_ok=True)
            r66.write(o / "none.mp4", small, 24.0, "10")
            for f in ("src.mp4", "prompt.txt", "meta.json"):
                if not (o / f).exists():
                    os.symlink(os.path.realpath(d / f), o / f)
            n += 1
    print("prepared", n, flush=True)


def root(arm):
    import av
    from PIL import Image
    m = deletes()
    n = 0
    for i, e in m.items():
        p = O / f"h3_{arm}" / f"{i}__f1_s42.npz"
        dst = ER / f"predictions/s2_{arm}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if not p.exists() or dst.exists():
            n += p.exists()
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
        n += 1
    print(arm, "videos", n, flush=True)


if __name__ == "__main__":
    {"prep": prep, "root": lambda: root(sys.argv[2])}[sys.argv[1]]()
