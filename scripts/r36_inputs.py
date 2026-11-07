"""Round 36 part 2 inputs (no GPU): 12 set-H scenarios in the round-28 format (src.mp4 = none.mp4, 24 fps, 960x544,
96 frames, t_e = 8, pinned frame 11 = source frame 89), prompt.txt = oracle scene line (scripts/r32_oracle.py) + the
T1 prediction (runs/r31/pred/T1_H.json). -> runs/r36/inputs/<item>/"""
import json
import os
import sys
from pathlib import Path

import av
import numpy as np

R = Path("/path/to/project")
ITEMS = ["0017", "0023", "0047", "0050", "0053", "0089", "0110", "0113", "0125", "0143", "0179", "0191"]
T_E, N, T = 8, 96, 85  # pinned frame 11 = T + 3 * 1.25 = source frame 88.75 -> 89


def write(p, v, fps=24):
    with av.open(str(p), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = v.shape[2], v.shape[1], "yuv420p"
        st.options = {"crf": "16"}
        for f in v:
            for pk in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


def main():
    sys.path.insert(0, str(R / "scripts"))
    from r32_oracle import ORACLE
    T1 = json.load(open(R / "runs/r31/pred/T1_H.json"))
    ref = json.load(open(R / "runs/r31/pred/ref.json"))
    vids = {f.name[:4]: f for f in (R / "data/piq_full/videos").glob("*.mp4")}
    for s in ITEMS:
        name = next(n for n in T1 if n[2:6] == s)
        d = R / "runs/r36/inputs" / name
        d.mkdir(parents=True, exist_ok=True)
        with av.open(str(vids[s])) as c:
            fr = [x.to_ndarray(format="rgb24", width=960, height=544) for x in c.decode(video=0)]
        idx = np.clip(np.round(T - T_E * 30 / 24 + np.arange(N) * 30 / 24).astype(int), 0, len(fr) - 1)
        if not (d / "src.mp4").exists():
            write(d / "src.mp4", np.stack([fr[i] for i in idx]))
        if not (d / "none.mp4").exists():
            os.symlink(d / "src.mp4", d / "none.mp4")
        pred = T1[name].split("Prediction:")[-1].strip()
        (d / "prompt.txt").write_text(ORACLE[s] + " " + pred)
        json.dump({"pair": name, "t_e": T_E, "frames": N, "clip": vids[s].name, "t_src30": T, "real": ref[name],
                   "arm": "r36 oracle line + T1 prediction"}, open(d / "meta.json", "w"), indent=1)
        print(name, "| idx", idx[0], idx[11], idx[-1], "|", (d / "prompt.txt").read_text()[:160], flush=True)


if __name__ == "__main__":
    main()
