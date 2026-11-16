"""Round 99i: global_style free tokens start from the SOURCE graded into the edit's palette.

R7 (r99g): pixels rejected by the flow check are free (pure noise) -> large free areas invent content.
R8 (99h): free tokens start from the raw source at sigma 0.95 -> layout kept, appearance reverts to the source.
R9: free tokens start from LUT(source) at sigma 0.95, where LUT is a 3D colour map fitted on frame 0
(source -> image-model edited keyframe), so the hint carries the source layout and the edited palette.

usage: R52_RUN=runs/r99 python scripts/r99i.py build OUTDIR vid1,vid2,...
"""
import sys, os, json
from pathlib import Path
import numpy as np, cv2
from PIL import Image

sys.path.insert(0, "scripts")
import r52_common as C, r30_inputs as R30
from r99b import IDX

NB = 32


def fit_lut(src0, ed):
    a = cv2.GaussianBlur(src0, (0, 0), 3).reshape(-1, 3).astype(np.int64)
    b = cv2.GaussianBlur(ed, (0, 0), 3).reshape(-1, 3).astype(np.float64)
    q = a * NB // 256
    idx = (q[:, 0] * NB + q[:, 1]) * NB + q[:, 2]
    n = np.bincount(idx, minlength=NB ** 3).astype(np.float64)
    lut = np.stack([np.bincount(idx, weights=b[:, c], minlength=NB ** 3) for c in range(3)], -1)
    have = n >= 3
    lut[have] /= n[have, None]
    lut = lut.reshape(NB, NB, NB, 3)
    have = have.reshape(NB, NB, NB)
    from scipy import ndimage
    _, ind = ndimage.distance_transform_edt(~have, return_indices=True)
    lut = lut[ind[0], ind[1], ind[2]]
    for c in range(3):  # light smoothing across bins
        lut[..., c] = ndimage.gaussian_filter(lut[..., c], 1.0)
    return lut, float(have.mean())


def apply_lut(lut, fr):
    q = fr.astype(np.int64) * NB // 256
    return lut[q[..., 0], q[..., 1], q[..., 2]].round().clip(0, 255).astype(np.uint8)


def build(out, vids):
    out = Path(out)
    for vid in vids:
        d = out / vid
        d.mkdir(parents=True, exist_ok=True)
        srcd = C.O / "inputs_R7" / vid
        for f in ["meta.json", "none.mp4", "src.mp4", "prompt.txt"]:
            if not (d / f).exists():
                os.symlink((srcd / f).resolve(), d / f)
        s = C.src(vid)
        ed = np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB"))
        if ed.shape[:2] != s[0].shape[:2]:
            ed = cv2.resize(ed, (s[0].shape[1], s[0].shape[0]), interpolation=cv2.INTER_AREA)
        lut, cov = fit_lut(s[0], ed)
        g = np.stack([apply_lut(lut, f) for f in s])
        R30.write(d / "free_src.mp4", g[IDX])
        err = np.abs(apply_lut(lut, s[0]).astype(float) - cv2.GaussianBlur(ed, (0, 0), 3)).mean()
        print(vid, "bin coverage %.3f" % cov, "frame-0 fit err %.1f" % err, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3].split(","))
