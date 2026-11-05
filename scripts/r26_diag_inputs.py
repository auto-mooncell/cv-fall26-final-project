"""Round 26 diagnostics (duck delete brings yellow back; ramp ball hops onto the box -- prompt forcing?).
B: runs/r26/diag/inputs_del/piq_ball_hits_duck_center__0__delall : the duck removed from EVERY frame (the deleted frame's
   region pasted into the prefix frames 0..t_e-1, where the duck is still static), prompt = the 25 del text.
C: runs/r26/diag/inputs_noramp/ramp_{S,M,L} : the round-26 ramp inputs, prompt without the ramp sentence."""
import json, os
from pathlib import Path
import numpy as np
import av
R = Path("/path/to/project")
D = R / "runs/r26/diag"
def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
def write(p, v, fps=24):
    with av.open(str(p), "w") as c:
        s = c.add_stream("libx264", rate=fps); s.width, s.height, s.pix_fmt = v.shape[2], v.shape[1], "yuv420p"; s.options = {"crf": "10"}
        for f in v:
            for pk in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")): c.mux(pk)
        for pk in s.encode(): c.mux(pk)
src_d = R / "runs/r25/inputs2/piq_ball_hits_duck_center__0__del"
none, src = read(src_d / "none.mp4"), read(src_d / "src.mp4")
t_e = json.load(open(src_d / "meta.json"))["t_e"]
m = np.abs(none[t_e].astype(int) - src[t_e].astype(int)).max(-1) > 12
ys, xs = np.nonzero(m[:, int(m.shape[1] * 0.6):]); xs = xs + int(m.shape[1] * 0.6)  # the duck side only (the ball moves on the left)
y0, y1, x0, x1 = ys.min() - 8, ys.max() + 9, xs.min() - 8, xs.max() + 9
out = none.copy()
out[:t_e, y0:y1, x0:x1] = none[t_e, y0:y1, x0:x1]
d = D / "inputs_del/piq_ball_hits_duck_center__0__delall"; d.mkdir(parents=True, exist_ok=True)
write(d / "none.mp4", out)
json.dump({"pair": d.name, "t_e": t_e, "frames": len(out), "box": [int(x0), int(y0), int(x1), int(y1)]}, open(d / "meta.json", "w"))
(d / "prompt.txt").write_text((src_d / "prompt.txt").read_text().strip())
print("delall box", x0, y0, x1, y1, "t_e", t_e)
for sz in "SML":
    s = R / "runs/r26/inputs" / f"ramp_{sz}"
    d = D / "inputs_noramp" / f"ramp_{sz}"; d.mkdir(parents=True, exist_ok=True)
    for f in ("none.mp4", "meta.json", "src.mp4"):
        if not (d / f).exists(): os.symlink(os.path.realpath(s / f), d / f)
    (d / "prompt.txt").write_text("A fixed camera films a light wooden table indoors. A yellow tennis ball rolls on the table. "
                                 "A brown cardboard box stands on the table; it is a real, rigid object.")
print("ok")
