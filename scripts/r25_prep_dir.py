"""Held-out pseudo-pair format (480x272, 12 fps, 49 frames: source / cond / target / t_e / insert_mask / meta) for any
inputs dir of <pair>/{src,none,physics}.mp4 + meta.json, so the held-out-format methods (eval_heldout_pairs.py,
eval_ladder*.py, h3_edit.py) can run on it. insert_mask = largest component of |none - src| > 30 at t_e (3x3 opening).
Used for the 19 real clips (every comparison video should show every method, 5 x 6 like section 0).
Usage: r25_prep_dir.py INPUTS OUTDIR [--only piq_]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

R = Path("/path/to/project")
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import eval_pcve_paste as E  # noqa: E402


def main():
    inp, od = Path(sys.argv[1]), Path(sys.argv[2])
    only = sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--only" else ""
    od.mkdir(parents=True, exist_ok=True)
    for d in sorted(inp.iterdir()):
        if not (d / "none.mp4").exists() or not d.name.startswith(only) or (od / f"pair_{d.name}.npz").exists():
            continue
        t_e = json.loads((d / "meta.json").read_text())["t_e"]
        sv, nv = E.read(d / "src.mp4"), E.read(d / "none.mp4")
        diff = np.abs(nv[t_e].astype(np.int16) - sv[t_e].astype(np.int16)).max(-1) > 30
        diff = ndimage.binary_opening(diff, np.ones((3, 3)))
        lab, n = ndimage.label(diff)
        m = lab == (int(np.argmax(ndimage.sum(diff, lab, range(1, n + 1)))) + 1)
        src, t12 = E.down(sv, t_e)
        cond, _ = E.down(nv, t_e)
        tgt, _ = E.down(E.read(d / "physics.mp4"), t_e) if (d / "physics.mp4").exists() else (cond, None)
        im = cv2.resize(m.astype(np.float32), (src.shape[2], src.shape[1]), interpolation=cv2.INTER_AREA) > 0.3
        meta = json.dumps({"kind": "dir_" + inp.name, "pair": d.name, "t_e24": t_e, "fps": 12, "frames": int(len(src))}).encode()
        np.savez_compressed(od / f"pair_{d.name}.npz", source=src, cond=cond, target=tgt, t_e=np.int32(t12),
                            insert_mask=im, meta=np.frombuffer(meta, np.uint8))
        print(d.name, src.shape, "t_e12", t12, "mask px", int(im.sum()), flush=True)


if __name__ == "__main__":
    main()
