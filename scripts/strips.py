"""strips.py ARM KIND OUT.jpg case1 case2 ... : rows GT / input E / output, 8 frames, with scorer track dots on output."""
import sys, av, numpy as np, cv2
from pathlib import Path

arm, kind, outp = sys.argv[1], sys.argv[2], sys.argv[3]
cases = sys.argv[4:]
R = Path("runs/r55/eval_root")


def frames(p):
    with av.open(str(p)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def strip(fr, idx, label, w=240, h=135, dots=None):
    cells = []
    for i in idx:
        f = fr[min(i, len(fr) - 1)].copy()
        if dots is not None:
            for uv in dots:
                if i < len(uv) and np.isfinite(uv[i]).all():
                    x, y = uv[i]
                    sx, sy = f.shape[1] / 1.0, f.shape[0] / 1.0
                    cv2.circle(f, (int(x * sx) if x <= 1.5 else int(x), int(y * sy) if y <= 1.5 else int(y)), 9, (255, 0, 255), 3)
        f = cv2.resize(f, (w, h))
        cv2.putText(f, str(i), (w - 30, 14), 0, 0.45, (255, 255, 0), 1)
        cells.append(f)
    r = np.concatenate(cells, 1)
    cv2.putText(r, label, (4, 14), 0, 0.45, (255, 255, 0), 1)
    return r


rows = []
for c in cases:
    scene, case = c.split("__")
    gt = frames(R / "scenes" / scene / "cases" / case / "video.mp4")
    out = frames(R / "predictions" / f"s2_{arm}" / "videos" / scene / f"{case}.mp4")
    e = frames(Path(f"runs/r104/inputs_{kind}") / c / "e_full.mp4")
    T = len(out)
    idx = np.linspace(0, T - 1, 8).round().astype(int)
    tr = np.load(R / "predictions" / f"s2_{arm}" / "pred_tracks" / f"{c}.npz")
    dots = [tr[k] for k in tr.files if k.endswith("__uv")]
    rows += [strip(gt, idx, c[:40] + " GT"), strip(e, idx, "input E"), strip(out, idx, "OUTPUT (scorer tracks)", dots=dots),
             np.zeros((6, 1920, 3), np.uint8)]
cv2.imwrite(outp, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("ok", len(cases))
