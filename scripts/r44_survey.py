"""Round 44 survey (no GPU): inventory of the three new real-video sets + contact sheets for picking fixed-camera clips.
Per clip: fps, frames, size, camera-motion proxy (median abs difference of the border band between first and last
frame, at 160x90) -> runs/r44/survey.json. Sheets runs/r44/sheet_<set>_<k>.jpg: one row per clip = 4 frames
(0, 1/3, 2/3, last) with its id. Usage (venv cosmos25): python -I r44_survey.py pisa|morph|iris  (-> survey_<set>.json)"""
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r44"
D = R / "data"


def clips():
    out = {}
    for p in sorted((D / "pisabench_real/real").glob("*/movie.mp4")):
        out[f"pisa/{p.parent.name}"] = p
    for p in sorted((D / "morpheus_real/real-world-cropped").glob("*/*/*.mp4")):
        out[f"morph/{p.parent.parent.name}/{p.parent.name.split('_fps')[0]}"] = p
    for p in sorted(D.glob("iris/*/*/*.mp4")):
        if ".cache" in p.parts:
            continue
        out[f"iris/{p.parent.parent.name}/{p.parent.name}/{p.stem}"] = p
    return out


def frames(p, idx):
    """decode once with PyAV (no libGL on CPU nodes); keep 320-wide copies of every frame, return the idx(n) ones"""
    with av.open(str(p)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        fps = float(st.average_rate or 0)
        w, h = st.codec_context.width, st.codec_context.height
        small = [np.asarray(f.to_image().resize((320, max(1, int(round(320 * h / w)))), Image.BILINEAR))
                 for f in c.decode(video=0)]
    n = len(small)
    return n, fps, w, h, [small[max(0, min(n - 1, f))] for f in idx(n)]


def border_motion(a, b):
    g = [np.asarray(Image.fromarray(x).convert("L").resize((160, 90), Image.BILINEAR), dtype=np.int16) for x in (a, b)]
    m = np.ones((90, 160), bool)
    m[10:80, 16:144] = False
    return float(np.median(np.abs(g[0] - g[1])[m]))


def main():
    O.mkdir(parents=True, exist_ok=True)
    meta, rows = {}, {}
    want = sys.argv[1]
    for cid, p in clips().items():
        if not cid.startswith(want + "/"):
            continue
        n, fps, w, h, fr = frames(p, lambda n: [0, n // 3, 2 * n // 3, n - 1])
        meta[cid] = {"path": str(p), "frames": n, "fps": round(fps, 2), "w": w, "h": h,
                     "sec": round(n / fps, 2) if fps else None, "border": round(border_motion(fr[0], fr[-1]), 1)}
        tiles = []
        for im in fr:
            t = Image.fromarray(im).resize((240, int(round(240 * h / w))) if w else (240, 135))
            t = t.crop((0, 0, 240, 135)) if t.height >= 135 else t.resize((240, 135))
            tiles.append(np.asarray(t))
        row = Image.fromarray(np.concatenate(tiles, 1))
        ImageDraw.Draw(row).text((3, 2), f"{cid} {n}f {fps:.0f}fps b={meta[cid]['border']}", fill=(255, 255, 0))
        rows.setdefault(cid.split("/")[0], []).append(np.asarray(row))
        print(cid, meta[cid], flush=True)
    json.dump(meta, open(O / f"survey_{want}.json", "w"), indent=1)
    for s, rs in rows.items():
        for k in range(0, len(rs), 24):
            Image.fromarray(np.concatenate(rs[k:k + 24], 0)).save(O / f"sheet_{s}_{k // 24:02d}.jpg", quality=80)
    print("survey done", {s: len(r) for s, r in rows.items()})


if __name__ == "__main__":
    sys.exit(main())
