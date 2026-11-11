"""Round 53 source windows from Physics-IQ (CC BY 4.0, fixed camera, 4K 30 fps): 96 frames on a 24 fps clock (source frame
start + k * 1.25), resized to 967x544 and centre-cropped to 960x544 -> runs/r53/src/<win>/src.mp4 + meta.json, and a
pixel grid of frame 11 (runs/r53/grid_<win>.jpg) for setting the edit boxes. Usage (venv sgr_vdn_h3): r53_frames.py"""
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r53"
sys.path.insert(0, str(R / "scripts"))
RAW = R / "data/piq_full/videos"
WIN = {  # window id: (clip file, first source frame)
    "Q35": ("0035_full-videos_30FPS_perspective-center_take-1_trimmed-block-domino.mp4", 60),
    "Q56": ("0056_full-videos_30FPS_perspective-center_take-1_trimmed-duck-and-dominos.mp4", 60),
}


def window(path, start):
    with av.open(str(path)) as c:
        fr = [f.to_ndarray(format="rgb24", width=967, height=544) for f in c.decode(video=0)]
    idx = [min(len(fr) - 1, int(round(start + k * 1.25))) for k in range(96)]
    return np.stack([fr[i][:, 3:963] for i in idx]), idx


def main():
    import r36_inputs as I
    for w, (fn, st) in WIN.items():
        d = O / "src" / w
        d.mkdir(parents=True, exist_ok=True)
        v, idx = window(RAW / fn, st)
        I.write(d / "src.mp4", v)
        json.dump({"clip": f"physics_iq/{fn}", "licence": "CC BY 4.0", "fps": 30, "src_frames": idx,
                   "resize": [967, 544], "crop_x": 3}, open(d / "meta.json", "w"))
        g = Image.fromarray(v[11]).resize((1920, 1088))
        dr = ImageDraw.Draw(g)
        for x in range(0, 960, 20):
            dr.line([(2 * x, 0), (2 * x, 1088)], fill=(255, 0, 0) if x % 100 == 0 else (90, 90, 90), width=1)
            if x % 100 == 0:
                dr.text((2 * x + 3, 3), str(x), fill=(255, 0, 0))
        for y in range(0, 544, 20):
            dr.line([(0, 2 * y), (1920, 2 * y)], fill=(255, 0, 0) if y % 100 == 0 else (90, 90, 90), width=1)
            if y % 100 == 0:
                dr.text((3, 2 * y + 3), str(y), fill=(255, 0, 0))
        g.crop((0, 300, 1920, 1088)).save(O / f"grid_{w}.jpg", quality=85)
        strip = np.concatenate([np.asarray(Image.fromarray(v[k]).resize((320, 181))) for k in (0, 11, 24, 36, 48, 60, 95)], 1)
        Image.fromarray(strip).save(O / f"strip_{w}.jpg", quality=85)
        print(w, len(idx), idx[0], idx[11], idx[-1], flush=True)


if __name__ == "__main__":
    main()
