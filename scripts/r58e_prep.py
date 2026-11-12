"""Round 58e (adds with the object guaranteed in the context): the Qwen-Image edit of frame 11 carried into all 81
frames by round 50's camera compensation (r50_stab: SIFT + RANSAC homographies from the frames, warp_paste with the
added-region mask, feathered 2 px). Arm C (Copy, no generator) = that video. inputs_P/<vid>: none.mp4 = C at the H3
clock (96 frames), src.mp4 = the source, prompt and t_e from arm A. Run with R52_RUN=runs/r58 (cosmos25 + cv).
  prep     -> runs/r58/C/<vid>.npz, runs/r58/inputs_P/<vid>/, runs/r58/qedit/<vid>_mask.png where missing"""
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402
import r50_stab as R50  # noqa: E402

IDX = np.round(np.arange(96) * 80 / 95).astype(int)


def qmask(a, b):
    """r52_qedit.mask (copied to avoid its model imports): |edited - source| > 18, opened, big components, dilated."""
    m = (np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1) > 18).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] >= 0.15 * big:
                keep[lab == k] = 1
    return cv2.dilate(keep, np.ones((11, 11), np.uint8)) > 0


def main():
    import r30_inputs as R30
    for vid, it in sorted(C.items().items()):
        if it["sub"] != "addcam":
            continue
        s = C.src(vid)
        ed = np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB"))
        mp = C.O / "qedit" / f"{vid}_mask.png"
        if not mp.exists():
            Image.fromarray(qmask(ed, s[11]).astype(np.uint8) * 255).save(mp)
        m = (np.asarray(Image.open(mp).convert("L")) > 127).astype(np.float32)
        mf = cv2.GaussianBlur(m, (0, 0), 2.0)[..., None]
        H = R50.homographies(s)
        cp = R50.warp_paste(s, ed, mf, H)
        dst = C.O / "C" / f"{vid}.npz"
        dst.parent.mkdir(exist_ok=True)
        C.save(dst, cp)
        a, d = C.O / "inputs_A" / vid, C.O / "inputs_P" / vid
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", cp[IDX])
        R30.write(d / "src.mp4", s[IDX])
        shutil.copy(a / "prompt.txt", d / "prompt.txt")
        json.dump(dict(json.load(open(a / "meta.json")), arm="r58e P (Copy prefix: frame-11 edit warp-pasted)"), open(d / "meta.json", "w"))
        print(vid, "mask px", int(m.sum()), flush=True)
    for arm in ("PS", "PD"):
        o = C.O / f"h3_{arm}"
        o.mkdir(exist_ok=True)
        if not (o / "prompts_cl").exists():
            os.symlink(C.O / "h3_A/prompts_cl", o / "prompts_cl")


if __name__ == "__main__":
    main()
