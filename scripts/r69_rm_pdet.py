"""Round 69 set R (no GPU): PisaBench detail sheets for pre-filtered clips. Per clip: frame 0 with the annotated object
points numbered (red = patch changed by frame 150), then frames 15, 30, 50, 150; prints per point the first frame its
patch changes (> 20). -> runs/r69/rm/survey/pdet_<k>.jpg, pdet.json. Usage: python r69_rm_pdet.py ID ..."""
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r69/rm/survey"
TW = 150
FS = (0, 15, 30, 50, 150)


def main():
    rows, res = [], {}
    for cid in sys.argv[1:]:
        d = R / "data/pisabench_real/real" / cid
        info = json.load(open(d / "clip_info.json"))
        with av.open(str(d / "movie.mp4")) as c:
            st = c.streams.video[0]
            w, h = st.codec_context.width, st.codec_context.height
            fr = []
            for i, f in enumerate(c.decode(video=0)):
                if i > 150:
                    break
                fr.append(f.to_ndarray(format="rgb24", width=w // 4, height=h // 4).astype(np.int16))
        a = fr[0]
        first = []
        for k, p in enumerate(info["points"]):
            if not p["positive"]:
                first.append(None)
                continue
            x, y = [int(v / 4) for v in p["positive"][0]]
            sl = (slice(max(0, y - 6), y + 7), slice(max(0, x - 6), x + 7))
            t = next((t for t in range(len(fr)) if np.abs(fr[t][sl] - a[sl]).mean() > 20), None)
            end = float(np.abs(fr[-1][sl] - a[sl]).mean())
            first.append([t, round(end, 1)])
        res[cid] = {"prompt": info["prompt"], "first": first, "pts": [p["positive"][0] if p["positive"] else None
                                                                      for p in info["points"]]}
        tiles = []
        for j, f in enumerate(FS):
            im = Image.fromarray(fr[min(f, len(fr) - 1)].astype(np.uint8)).resize((TW, TW))
            dr = ImageDraw.Draw(im)
            if j == 0:
                for k, p in enumerate(info["points"]):
                    if not p["positive"]:
                        continue
                    x, y = [v * TW / w for v in p["positive"][0]]
                    col = (255, 0, 0) if first[k] and first[k][1] > 25 else (0, 255, 0)
                    dr.text((x - 3, y - 6), str(k), fill=col)
                dr.text((2, 2), cid, fill=(255, 255, 0))
            dr.text((2, TW - 11), str(f), fill=(255, 255, 0))
            tiles.append(np.asarray(im))
        rows.append(np.concatenate(tiles, 1))
        print(cid, info["prompt"], first, flush=True)
    per = 20
    for k in range(0, len(rows), per):
        rs = rows[k:k + per]
        while len(rs) % 2:
            rs.append(np.zeros_like(rs[0]))
        cols = [np.pad(np.concatenate(rs[i::2], 0), ((0, 0), (0, 6), (0, 0)), constant_values=255) for i in range(2)]
        Image.fromarray(np.concatenate(cols, 1)).save(O / f"pdet_{k // per}.jpg", quality=82)
    json.dump(res, open(O / "pdet.json", "w"))


if __name__ == "__main__":
    main()
