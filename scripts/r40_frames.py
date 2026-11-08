"""Round 40 step 1 (no GPU): source windows for the chosen Perception Test clips in the round-28 / 30 format: 96 frames at
24 fps from source frame ts - 10 (pinned frame 11 = source ts + 3.75, ts = release + 3), 960x544, the last real frame held
when the clip ends. -> runs/r40/src/<clip>/src.mp4 + meta.json, grids of pinned frame 11 (runs/r40/grid11_<k>.jpg, 4 per
sheet) and 8-frame strips of the window (runs/r40/win_strips.jpg)."""
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
D = R / "data/real_ptest"
O = R / "runs/r40"
sys.path.insert(0, str(R / "scripts"))
import r30_inputs as R30  # noqa: E402  (write)
import r38_prep as P38  # noqa: E402  (grid)

CLIPS = ["pt_video_6400_0", "pt_video_5_2", "pt_video_5878_0", "pt_video_6480_2", "pt_video_3240_0", "pt_video_4119_2",
         "pt_video_449_1"]
KS = (0, 11, 20, 32, 48, 64, 80, 95)


def main():
    cands = json.load(open(O / "cands.json"))
    rec = {r["id"]: r for r in cands["hit"] + cands["free"]}
    man = {c["id"]: c for c in json.load(open(D / "manifest.json"))["clips"]}
    grids, strips = [], []
    for cid in CLIPS:
        c, r = man[cid], rec[cid]
        ts = r["ts"]
        with av.open(str(D / c["clip"])) as f:
            fr = [x.to_ndarray(format="rgb24", width=960, height=544) for x in f.decode(video=0)]
        idx = np.clip(np.round(ts - 10 + np.arange(96) * 30 / 24).astype(int), 0, len(fr) - 1)
        v = np.stack([fr[i] for i in idx])
        d = O / "src" / cid
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "src.mp4", v)
        held = int((idx == len(fr) - 1).sum() - 1)
        json.dump({"clip": cid, "ts": ts, "real_window_frames": 96 - held, "rec": r}, open(d / "meta.json", "w"), indent=1)
        g = P38.grid(v[11], cid.replace("pt_video_", "") + f" held{held}")
        # static seed boxes in 960x544 coordinates
        im = Image.fromarray(g)
        dr = ImageDraw.Draw(im)
        for n, lab, b in r["statics"]:
            bb = [b[0] * 0.75, b[1] * 544 / 720, b[2] * 0.75, b[3] * 544 / 720]
            dr.rectangle(bb, outline=(0, 255, 255), width=2)
            dr.text((bb[0] + 3, bb[1] + 3), lab, fill=(0, 255, 255))
        grids.append(np.asarray(im))
        st = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[k]).resize((240, 136))) for k in KS], 1))
        ImageDraw.Draw(st).text((3, 2), cid + f" held {held}", fill=(255, 255, 0))
        strips.append(np.asarray(st))
        print(cid, "ts", ts, "held", held, flush=True)
    while len(grids) % 4:
        grids.append(np.zeros_like(grids[0]))
    for k in range(0, len(grids), 4):
        Image.fromarray(np.concatenate([np.concatenate(grids[k:k + 2], 1), np.concatenate(grids[k + 2:k + 4], 1)], 0)).save(
            O / f"grid11_{k // 4}.jpg", quality=85)
    Image.fromarray(np.concatenate(strips, 0)).save(O / "win_strips.jpg", quality=85)
    print("frames done")


if __name__ == "__main__":
    main()
