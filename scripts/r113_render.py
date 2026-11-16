"""Round 113 render: the F4-A plans (runs/r113/pred) composited exactly as round 70 composited D4g (src/tracks.render:
source pixels along the plans over a clean plate) -> predictions/trk_f4a (the no-generator arm), then round 103's H3
pipeline unchanged with only the composite swapped (frames -> caption -> inputs -> H3 f1 inject 0.85 seeds 42/2/3) ->
predictions/H3F4A_s<seed>. One variable vs H3D4G: the plans (F4-A instead of D4g).
  comp | frames | inputs | root SEED   (cosmos25 + cv)"""
import os
os.environ.setdefault("CR_MAX_FRAC", "0.12")
import json, sys
from pathlib import Path
import numpy as np

R = Path("/path/to/project")
sys.path[:0] = [str(R / "scripts"), str(R / "src")]
import eval_pcve_paste as E  # noqa: E402
E.EVAL = R / "runs/r70/eval_root"
import tracks as TR  # noqa: E402
import r103  # noqa: E402

O = R / os.environ.get("R113_O", "runs/r113")
ARM = os.environ.get("R113_ARM", "F4A")  # trk_f4a / H3F4A; round 113b: F4B
EV = R / "runs/r70/eval_root"
r103.O = O
r103.comp = lambda e: EV / f"predictions/trk_{ARM.lower()}/videos" / e["scene"] / f"{e['case_id']}.mp4"


def write(p, frames, fps=24):
    import av
    p.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(p), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.height, st.width = frames.shape[1] // 2 * 2, frames.shape[2] // 2 * 2
        st.pix_fmt, st.options = "yuv420p", {"crf": "18"}
        for f in frames:
            for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:st.height, :st.width]), format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


def comp():
    n = 0
    for i, e in r103.cases().items():
        dst = r103.comp(e)
        pf = O / "pred" / f"{i}.npz"
        if dst.exists() or not pf.exists():
            continue
        case = TR.load_case(e)
        z = np.load(pf)
        pred = {k: z[k] for k in z.files}
        write(dst, TR.render(case, pred))
        n += 1
        print("comp", i, flush=True)
    print("composites", n, flush=True)


def root(seed):
    import av
    from PIL import Image
    for i, e in r103.cases().items():
        dst = EV / f"predictions/H3{ARM}_s{seed}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        p = O / "h3" / f"{i}__f1_s{seed}.npz"
        if not p.exists():
            if r103.comp(e).exists():
                os.symlink(os.path.realpath(r103.comp(e)), dst)
            continue
        g = np.load(p)["gen"]
        write(dst, np.stack([np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)) for f in g[:96]]))
    print("root", seed, flush=True)


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "root":
        root(sys.argv[2])
    elif a == "comp":
        comp()
    else:
        {"frames": r103.frames, "inputs": r103.inputs}[a]()
