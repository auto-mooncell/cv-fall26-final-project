"""Round 44 step 1 (no GPU): source windows for the lab clips in the round-40 format: 96 frames on a 24 fps clock,
pinned frame 11 = source frame e, frame k = source e + (k - 11) * fps / 24 (real speed; the last real frame is held when
the clip ends), cropped to a 16:9 box (x0, y0, w) in source pixels and resized to 960x544.
-> runs/r44/src/<item>/src.mp4 + meta.json, grids of pinned frame 11 (runs/r44/grid11_<k>.jpg, 4 per sheet, with the
round-38 coordinate grid) and 8-frame strips of each window (runs/r44/win_strips.jpg).
Usage (venv cosmos25): python -I r44_frames.py [ITEM ...]  (the sheets always cover every item)"""
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r44"
sys.path.insert(0, str(R / "scripts"))
import r30_inputs as R30  # noqa: E402  (write)
import r38_prep as P38  # noqa: E402  (grid)
import r44_survey as S  # noqa: E402  (clips)

# item: (clip id, e = source frame at pinned frame 11, crop (x0, y0, w) in source pixels; h = w * 544 / 960)
ITEMS = {
 "P1": ("pisa/0021", 16, (0, 270, 1080)),
 "P2": ("pisa/0020", 16, (0, 270, 1080)),
 "P3": ("pisa/0137", 14, (0, 270, 1080)),
 "P4": ("pisa/0023", 24, (0, 270, 1080)),
 "M1": ("morph/rolling_orange/video_0", 45, (0, 300, 1280)),
 "M2": ("morph/sliding_book/video_3", 30, (0, 300, 1280)),
 "M3": ("morph/rolling_full_can/video_1", 20, (0, 300, 1280)),
 "I1": ("iris/Hitting_cones/slow/01", 100, (0, 0, 3840)),
 "I2": ("iris/Hitting_cones/mid/01", 92, (0, 0, 3840)),
 "I4": ("iris/Sliding_cone/cone_45/01", 40, (0, 0, 3840)),
}
KS = (0, 11, 20, 32, 48, 64, 80, 95)


def window(p, e, crop):
    x0, y0, w = crop
    h = int(round(w * 544 / 960))
    with av.open(str(p)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        fps = float(st.average_rate)
        fr = [np.asarray(f.to_image().crop((x0, y0, x0 + w, y0 + h)).resize((960, 544), Image.BICUBIC))
              for f in c.decode(video=0)]
    idx = np.round(e + (np.arange(96) - 11) * fps / 24).astype(int)
    held = int((idx > len(fr) - 1).sum())
    idx = np.clip(idx, 0, len(fr) - 1)
    return np.stack([fr[i] for i in idx]), fps, held, idx


def main():
    cl = S.clips()
    grids, strips = [], []
    redo = set(sys.argv[1:]) or set(ITEMS)
    for it, (cid, e, crop) in ITEMS.items():
        d = O / "src" / it
        if it in redo or not (d / "src.mp4").exists():
            v, fps, held, idx = window(cl[cid], e, crop)
            d.mkdir(parents=True, exist_ok=True)
            R30.write(d / "src.mp4", v)
            json.dump({"clip": cid, "path": str(cl[cid]), "e": e, "crop": crop, "fps": fps, "held": held,
                       "src_frames": idx.tolist()}, open(d / "meta.json", "w"), indent=1)
        else:
            import r37_run as R37
            v, m = R37.read(d / "src.mp4"), json.load(open(d / "meta.json"))
            fps, held = m["fps"], m["held"]
        grids.append(P38.grid(v[11], f"{it} {cid} held{held}"))
        st = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[k]).resize((240, 136))) for k in KS], 1))
        ImageDraw.Draw(st).text((3, 2), f"{it} {cid} held {held}", fill=(255, 255, 0))
        strips.append(np.asarray(st))
        print(it, cid, "fps", fps, "held", held, flush=True)
    while len(grids) % 4:
        grids.append(np.zeros_like(grids[0]))
    for k in range(0, len(grids), 4):
        Image.fromarray(np.concatenate([np.concatenate(grids[k:k + 2], 1), np.concatenate(grids[k + 2:k + 4], 1)], 0)).save(
            O / f"grid11_{k // 4}.jpg", quality=85)
    Image.fromarray(np.concatenate(strips, 0)).save(O / "win_strips.jpg", quality=85)
    print("frames done")


if __name__ == "__main__":
    main()
