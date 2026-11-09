"""Round 46 placement aid (no GPU): for the chosen Physics-IQ clips, the moving objects' footprint per source frame
(difference from the clip's median frame at 1920x1080, |d| > 30, eroded), bbox of the changed pixels every frame
-> runs/r46/track_<name>.json {frame: [x0, y0, x1, y1] in 3840x2160 px}, and runs/r46/track_<name>.jpg = frame 60 with
the path coloured by time (red early -> blue late) and yellow boxes + frame numbers every 6 frames.
Usage (venv cosmos25): python -I r46_track.py NAME [NAME ..]"""
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
O = R / "runs/r46"
D = R / "data/piq_full/videos"


def main():
    O.mkdir(parents=True, exist_ok=True)
    for n in sys.argv[1:]:
        p = next(iter(D.glob(f"*trimmed-{n}.mp4")))
        with av.open(str(p)) as c:
            fr = [np.asarray(f.to_image().resize((1920, 1080), Image.BILINEAR)) for f in c.decode(video=0)]
        v = np.stack(fr)
        bg = np.median(v[::4].astype(np.float32), 0)
        base = v[60].astype(np.float32).copy()
        out, boxes = {}, []
        for k in range(60, len(v)):
            d = np.abs(v[k].astype(np.float32) - bg).mean(2)
            m = np.asarray(Image.fromarray((d > 30).astype(np.uint8) * 255).filter(ImageFilter.MinFilter(5))) > 0
            if m.sum() < 40:
                continue
            t = (k - 60) / (len(v) - 60)
            base[m] = 0.6 * base[m] + 0.4 * np.array([255 * (1 - t), 60, 255 * t])
            ys, xs = np.nonzero(m)
            b = [int(xs.min()) * 2, int(ys.min()) * 2, int(xs.max()) * 2, int(ys.max()) * 2]
            out[k] = b
            if k % 6 == 0:
                boxes.append((k, b))
        im = Image.fromarray(base.clip(0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        for k, b in boxes:
            bb = [x // 2 for x in b]
            dr.rectangle(bb, outline=(255, 255, 0), width=2)
            dr.text((bb[0] + 2, bb[3] + 2), str(k), fill=(255, 255, 0))
        for x in range(0, 1920, 240):
            dr.line([(x, 0), (x, 1080)], fill=(0, 255, 255), width=1)
            dr.text((x + 2, 2), str(x * 2), fill=(0, 255, 255))
        for y in range(0, 1080, 135):
            dr.line([(0, y), (1920, y)], fill=(0, 255, 255), width=1)
            dr.text((2, y + 2), str(y * 2), fill=(0, 255, 255))
        im.save(O / f"track_{n}.jpg", quality=85)
        json.dump(out, open(O / f"track_{n}.json", "w"))
        print(n, "frames with motion", len(out), "first", min(out) if out else None, "last", max(out) if out else None,
              flush=True)
    print("track done")


if __name__ == "__main__":
    main()
