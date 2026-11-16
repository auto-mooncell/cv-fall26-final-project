"""diagE.py KIND SUF OUT.jpg case t1,t2 : per frame: source | E | E with free (red) and zone (green outline) overlay | output."""
import sys, av, numpy as np, cv2
from pathlib import Path

kind, suf, outp, case, ts = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], [int(x) for x in sys.argv[5].split(",")]
arm = sys.argv[6] if len(sys.argv) > 6 else None
d = Path(f"runs/r104/inputs_{kind}{suf}") / case


def frames(p):
    with av.open(str(p)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


E = frames(d / "e_full.mp4")
S = frames(d / "src.mp4")
fr = np.unpackbits(np.load(Path(f"runs/r104/free_{kind}{suf}") / f"{case}.npz")["free"]).reshape(-1, 360, 640)
zn = np.unpackbits(np.load(Path(f"runs/r104/zones_{kind}{suf}") / f"{case}.npz")["zone"]).reshape(-1, 360, 640)
O = None
if arm:
    sc, cs = case.split("__")
    O = frames(Path("runs/r55/eval_root/predictions") / f"s2_{arm}" / "videos" / sc / f"{cs}.mp4")
rows = []
W, H = 640, 360
for t in ts:
    e = cv2.resize(E[t], (W, H))
    s = cv2.resize(S[min(t * len(S) // len(E), len(S) - 1)], (W, H))
    ti = min(t * fr.shape[0] // len(E), fr.shape[0] - 1)
    ov = e.copy()
    ov[fr[ti] > 0] = (0.5 * ov[fr[ti] > 0] + [127, 0, 0]).astype(np.uint8)
    cnt, _ = cv2.findContours(zn[ti].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnt, -1, (0, 255, 0), 1)
    cells = [s, e, ov] + ([cv2.resize(O[min(t, len(O) - 1)], (W, H))] if O else [])
    for c, l in zip(cells, ["src t%d" % t, "E", "free(red) zone(green)", "output"]):
        cv2.putText(c, l, (5, 18), 0, 0.6, (255, 255, 0), 2)
    rows.append(np.concatenate(cells, 1))
cv2.imwrite(outp, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("ok", len(E), len(S), fr.shape)
