"""Round 50b source windows (no GPU): 4 s windows (96 frames at 24 fps) cut from real handheld WISA-80K clips
(qihoo360/WISA-80K, Apache-2.0), centre crop to 960x544. The camera motion is the real one.
-> runs/r50b/src/<win>/{src.mp4, meta.json}, runs/r50b/win_strips.jpg (frames 0, 6, 11, 24, 40, 56, 72, 95)
Usage (venv cosmos25): python -I r50b_frames.py"""
import glob
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r50b"
sys.path.insert(0, str(R / "scripts"))
import r30_inputs as R30  # noqa: E402  (write)

WINS = {"C6": ("c676c92e2f", 90), "B8": ("89ebd942e8", 60), "T3": ("3158e4eb07", 170), "D4": ("d47f7515c6", 140)}
SHOW = (0, 6, 11, 24, 40, 56, 72, 95)


def main():
    strips = []
    for w, (cid, start) in WINS.items():
        p = glob.glob(str(R / "data/wisa/clips" / f"{cid}*"))[0]
        with av.open(p) as c:
            st = c.streams.video[0]
            fps = float(st.average_rate)
            idx = [int(round(start + i * fps / 24.0)) for i in range(96)]
            need = set(idx)
            fr = {i: f.to_image() for i, f in enumerate(c.decode(video=0)) if i in need}
        iw, ih = fr[idx[0]].size
        W = min(iw, ih * 960 / 544)
        H = W * 544 / 960
        x0, y0 = (iw - W) / 2, (ih - H) / 2
        v = np.stack([np.asarray(fr[i].resize((960, 544), Image.BICUBIC, box=(x0, y0, x0 + W, y0 + H))) for i in idx])
        d = O / "src" / w
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "src.mp4", v)
        json.dump({"clip": f"WISA-80K {Path(p).name}", "path": p, "fps": fps, "crop": [x0, y0, W], "src_frames": idx},
                  open(d / "meta.json", "w"), indent=1)
        s = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[i]).resize((480, 272))) for i in SHOW], 1))
        dr = ImageDraw.Draw(s)
        for j, i in enumerate(SHOW):
            dr.text((480 * j + 4, 4), f"{w} f{i} (src {idx[i]})", fill=(255, 255, 0))
        strips.append(np.asarray(s))
        print(w, cid, "fps", fps, "src", idx[0], "->", idx[-1], flush=True)
    Image.fromarray(np.concatenate(strips, 0)).save(O / "win_strips.jpg", quality=85)


if __name__ == "__main__":
    main()
