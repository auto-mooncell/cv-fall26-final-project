"""Round 58f inputs (fresh add set), self-contained (no B / inputs_A): for each item of runs/<R52_RUN>
  zones58/<vid>.npz  the SAM 2 track of the surface under the added object (r52_track), dilated 24 px, 81 -> 96 frames
  C/<vid>.npz        Copy: the Qwen-Image frame-11 edit warp-pasted into all 81 frames (r50_stab, mask feathered 2 px;
                     similarity fallback where the homography fails, see homs)
  inputs_P/<vid>/    none.mp4 = C at the H3 clock, src.mp4 = the source, prompt.txt = the Qwen3-VL caption of the edited
                     video (vlm.json, as round 52's inputs_A), meta t_e 8
Run with R52_RUN=runs/r58f (cosmos25 + cv)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402
import r51_common as C51  # noqa: E402
import r50_stab as R50  # noqa: E402
import r58e_prep as E  # noqa: E402

IDX = E.IDX


def homs(vid, s):
    """Fixed before any 58f output: the round-50 homographies, unless a frame has no estimate or a degenerate one (a
    corner moves more than one frame width); then the chained similarity model for the whole video, logged in
    runs/r58f/homography_fallback.json."""
    H = R50.homographies(s)
    c = np.array([[0, 0, 1], [C.W, 0, 1], [0, C.H, 1], [C.W, C.H, 1]], float).T
    disp = []
    for h in H:
        q = h @ c
        disp.append(np.inf if np.any(np.abs(q[2]) < 1e-6) else float(np.abs(q[:2] / q[2] - c[:2]).max()))
    bad = sum(d > C.W for d in disp) + sum(not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-6 for h in H)
    bad += getattr(R50.homographies, "last_fails", 0)
    if bad == 0:
        return H
    lp = C.O / "homography_fallback.json"
    log = json.load(open(lp)) if lp.exists() else {}
    log[vid] = {"bad_frames": int(bad), "model": "similarity, chained"}
    json.dump(log, open(lp, "w"), indent=1)
    print(vid, "homography fallback: similarity,", bad, "bad frames", flush=True)
    return R50.homographies_sim(s)


def main():
    import r30_inputs as R30
    vl = json.load(open(C.O / "vlm.json"))
    (C.O / "zones58").mkdir(exist_ok=True)
    (C.O / "C").mkdir(exist_ok=True)
    for vid, it in sorted(C.items().items()):
        d = C.O / "inputs_P" / vid
        if (d / "meta.json").exists():
            continue
        tr = C.O / "tracks" / f"{vid}.npz"
        qp = C.O / "qedit" / f"{vid}.png"
        if not tr.exists() or not qp.exists():
            print("skip (no track / edit)", vid, flush=True)
            continue
        m = C51.unpack(np.load(tr)["mask"]).astype(bool)
        z = np.stack([binary_dilation(f, iterations=24) for f in m])[IDX]
        np.savez_compressed(C.O / "zones58" / f"{vid}.npz", zone=np.packbits(z.reshape(-1)))
        s = C.src(vid)
        ed = np.asarray(Image.open(qp).convert("RGB"))
        mp = C.O / "qedit" / f"{vid}_mask.png"
        if not mp.exists():
            Image.fromarray(E.qmask(ed, s[11]).astype(np.uint8) * 255).save(mp)
        mk = (np.asarray(Image.open(mp).convert("L")) > 127).astype(np.float32)
        Hm = homs(vid, s)
        cp = R50.warp_paste(s, ed, cv2.GaussianBlur(mk, (0, 0), 2.0)[..., None], Hm)
        C.save(C.O / "C" / f"{vid}.npz", cp)
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", cp[IDX])
        R30.write(d / "src.mp4", s[IDX])
        (d / "prompt.txt").write_text(vl[vid]["caption"])
        json.dump({"pair": vid, "t_e": 8, "frames": 96, "arm": "r58f P (Copy prefix)", "kind": it["cat"]}, open(d / "meta.json", "w"))
        print(vid, "zone frac %.3f" % z.mean(), "mask px", int(mk.sum()), flush=True)


if __name__ == "__main__":
    main()
