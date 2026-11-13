"""Round 58g arm CF: Copy (runs/r58f/C) with the source's hands put back on top.
  a = hand mask (r58g_fg.py) dilated 3 px, feathered sigma 1.5 px;  CF = (1 - a) * C + a * src
Outside the pasted region C == src, so only pasted pixels change. -> runs/r58g/CF/<vid>.npz (gen, 81x544x960x3),
runs/r58g/cf_stats.json (per video: pasted-region frames, frames where the hand mask overlaps the paste, changed px),
runs/r58g/maskcheck/<vid>.jpg (hand mask overlaid on the source, 12 frames; a pipeline check, no arm shown)."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).parent))
import r58g_fg as G  # noqa: E402

FR = np.round(np.linspace(0, 80, 12)).astype(int)


def main():
    (G.O / "CF").mkdir(exist_ok=True)
    (G.O / "maskcheck").mkdir(exist_ok=True)
    sp = G.O / "cf_stats.json"
    st = json.load(open(sp)) if sp.exists() else {}
    for vid in G.vids():
        dst = G.O / "CF" / f"{vid}.npz"
        if dst.exists() or not (G.O / "fg" / f"{vid}.npz").exists():
            continue
        s = np.load(G.F / "src" / f"{vid}.npy")
        c = np.load(G.F / "C" / f"{vid}.npz")["gen"]
        m = G.load(vid)
        a = np.stack([cv2.GaussianBlur(binary_dilation(f, iterations=3).astype(np.float32), (0, 0), 1.5) for f in m])[..., None]
        cf = np.clip(np.round((1 - a) * c + a * s), 0, 255).astype(np.uint8)
        paste = np.abs(c.astype(np.int16) - s).max(-1) > 8
        ov = (m & paste).sum((1, 2))
        st[vid] = {"paste_frames": int((paste.sum((1, 2)) > 50).sum()), "overlap_frames": int((ov > 50).sum()),
                   "overlap_px_max": int(ov.max()), "changed_px": int((cf != c).any(-1).sum()),
                   "hand_frames": int(m.any((1, 2)).sum())}
        tmp = str(dst)[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, gen=cf)
        os.replace(tmp, dst)
        tl = []
        for k in FR:
            f = s[k].copy()
            f[m[k]] = (0.5 * f[m[k]] + [0, 127, 0]).astype(np.uint8)
            f[paste[k] & ~m[k]] = (0.5 * f[paste[k] & ~m[k]] + [127, 0, 127]).astype(np.uint8)
            tl.append(np.asarray(Image.fromarray(f).resize((240, 136), Image.BILINEAR)))
        Image.fromarray(np.concatenate([np.concatenate(tl[:6], 1), np.concatenate(tl[6:], 1)], 0)).save(
            G.O / "maskcheck" / f"{vid}.jpg", quality=85)
        json.dump(st, open(sp, "w"), indent=1)
        print(vid, st[vid], flush=True)


if __name__ == "__main__":
    main()
