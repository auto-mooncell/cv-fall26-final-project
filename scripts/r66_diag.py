"""Round 66 pilot diagnosis: why the slow-change zone fills the frame. Per item: fraction of the frame flagged by each
term (S cumulative vs edit frame, V cumulative, V-vs-S > 10), and V - S mean colour offset (per channel) on pixels
outside the v2 zone at a few frames, plus the residual after a per-frame per-channel linear fit."""
import sys
import numpy as np
import cv2
sys.path.insert(0, "/path/to/project/scripts")
import r66

for i in sys.argv[1:]:
    it = r66.ITEMS[i]
    S, V, _ = r66.load_pair(it)
    t_e = it[4]
    S3, V3 = r66.rs(S, 640, 360).astype(np.float32), r66.rs(V, 640, 360).astype(np.float32)
    T = len(S3)
    b = lambda x: cv2.GaussianBlur(x, (0, 0), 3)  # noqa: E731
    rS, rV = b(S3[t_e]), b(V3[t_e])
    fs = fv = fd = 0
    out = []
    for t in range(t_e + 1, T):
        fs = max(fs, (np.abs(b(S3[t]) - rS).max(-1) > 8).mean())
        fv = max(fv, (np.abs(b(V3[t]) - rV).max(-1) > 8).mean())
        d = np.abs(b(S3[t]) - b(V3[t])).max(-1)
        fd = max(fd, (d > 10).mean())
    for t in np.linspace(t_e, T - 1, 5).round().astype(int):
        bg = np.abs(b(S3[t]) - b(V3[t])).max(-1) < 40  # rough background (excludes objects)
        off = (V3[t][bg] - S3[t][bg]).mean(0)
        A = np.c_[S3[t][bg], np.ones(bg.sum())]
        res = []
        for c in range(3):
            coef, *_ = np.linalg.lstsq(A[:, [c, 3]], V3[t][bg][:, c], rcond=None)
            res.append(np.abs(A[:, [c, 3]] @ coef - V3[t][bg][:, c]).mean())
        out.append(f"t{t}: off {np.round(off, 1)} |d| {np.abs(V3[t][bg] - S3[t][bg]).mean():.1f} resid_after_fit {np.mean(res):.1f}")
    print(i, f"maxfrac S_cum {fs:.2f} V_cum {fv:.2f} VvsS>10 {fd:.2f}")
    for o in out:
        print("   ", o)
