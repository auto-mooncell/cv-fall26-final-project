"""Round 86 (pre-registered in RESEARCH.md): seed noise and softer path guidance on the PCVE deletes. Inputs are the
round-84 QZ inputs (path video, ROSE condition, static post-deletion caption) and regions, unchanged.
  arms: QZ85p seeds 2 / 3 (seed 42 = round 84), QZ95p seeds 42 / 2 / 3 (inject sigma 0.95 instead of 0.85)
  root ARM SEED BASE -> predictions/s2_<ARM>_s<SEED> (cases without a render link s2_<BASE>)"""
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r84  # noqa: E402

O = R / "runs/r86"


def root(arm, seed, base):
    import av
    from PIL import Image
    src = {"QZ85p": R / "runs/r84/h3_QZ85p" if seed == "42" else O / "h3_QZ85p", "QZ95p": O / "h3_QZ95p"}[arm]
    for i, e in r84.deletes().items():
        p = src / f"{i}__f1_s{seed}.npz"
        dst = R / f"runs/r55/eval_root/predictions/s2_{arm}_s{seed}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            old = R / f"runs/r55/eval_root/predictions/s2_{base}/videos" / e["scene"] / f"{e['case_id']}.mp4"
            if old.exists():
                os.symlink(os.path.realpath(old), dst)
            continue
        g = np.load(p)["gen"]
        with av.open(str(dst), "w") as c:
            s = c.add_stream("libx264", rate=24)
            s.width, s.height, s.pix_fmt = 1280, 720, "yuv420p"
            s.options = {"crf": "18"}
            for f in g[:96]:
                for pk in s.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                    c.mux(pk)
            for pk in s.encode():
                c.mux(pk)
    print("root", arm, seed, flush=True)


if __name__ == "__main__":
    root(sys.argv[2], sys.argv[3], sys.argv[4])
