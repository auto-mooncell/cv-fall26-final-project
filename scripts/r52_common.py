"""Round 52 (OpenVE-Bench pilot) shared helpers. 40 videos: 20 local_add + 20 local_remove drawn with rng 52 from
data/openve/OpenVE-Bench/benchmark_videos.csv. Window = the first 81 frames (shorter videos: the last frame repeated),
centre-cropped to 16:9 and resized to 960x544. Outputs of every arm: runs/r52/<arm>/<vid>.npz with gen = 81 frames,
544x960 uint8, written atomically; claims split the work between copies.
  select   -> runs/r52/items.json, runs/r52/src/<vid>.npy (81 x 544 x 960 x 3)"""
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
O = R / os.environ.get("R52_RUN", "runs/r52")  # round 58 reuses these scripts with R52_RUN=runs/r58
BENCH = R / "data/openve/OpenVE-Bench"
NF, W, H = 81, 960, 544


def items():
    return json.load(open(O / "items.json"))


def src(vid):
    return np.load(O / "src" / f"{vid}.npy")


def claim(dst):
    c = str(dst) + ".claim"
    try:
        if time.time() - os.path.getmtime(c) > 3600:
            os.remove(c)
    except OSError:
        pass
    try:
        os.close(os.open(c, os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def save(dst, frames):
    from PIL import Image
    T = len(frames)
    idx = np.clip(np.round(np.arange(NF) * (T - 1) / (NF - 1)).astype(int), 0, T - 1)
    g = np.stack([np.asarray(Image.fromarray(frames[i]).resize((W, H), Image.BILINEAR)) for i in idx])
    tmp = str(dst)[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, gen=g)
    os.rename(tmp, dst)


def select():
    import av
    from PIL import Image
    rows = list(csv.DictReader(open(BENCH / "benchmark_videos.csv")))
    rng = random.Random(52)
    out = {}
    (O / "src").mkdir(parents=True, exist_ok=True)
    for cat in ("local_add", "local_remove"):
        pool = [r for r in rows if r["edited_type"] == cat]
        for r in sorted(rng.sample(pool, 20), key=lambda r: r["original_video"]):
            vid = Path(r["original_video"]).stem[:4] + "_" + cat
            with av.open(str(BENCH / r["original_video"].replace("OpenVE-Bench/", ""))) as c:
                st = c.streams.video[0]
                fps = float(st.average_rate)
                fr = [f.to_image() for _, f in zip(range(NF), c.decode(video=0))]
            fr += [fr[-1]] * (NF - len(fr))
            w, h = fr[0].size
            cw = min(w, h * W / H)
            ch = cw * H / W
            x0, y0 = (w - cw) / 2, (h - ch) / 2
            v = np.stack([np.asarray(f.convert("RGB").resize((W, H), Image.BICUBIC, box=(x0, y0, x0 + cw, y0 + ch)))
                          for f in fr])
            np.save(O / "src" / f"{vid}.npy", v)
            out[vid] = {"cat": cat, "prompt": r["prompt"], "video": r["original_video"], "fps": fps}
            print(vid, cat, r["prompt"][:90], flush=True)
    json.dump(out, open(O / "items.json", "w"), indent=1)


if __name__ == "__main__":
    {"select": select}[sys.argv[1]]()
