"""Round 44 clip picking (no GPU): per candidate clip one row of 16 frames evenly over [a, b) (fractions of the clip),
each labelled with its source frame index -> runs/r44/timeline_<tag>.jpg (8 rows per sheet).
Usage (venv cosmos25): python -I r44_timeline.py TAG A B CLIP_ID [CLIP_ID ...]   (ids as in r44_survey.clips())"""
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r44_survey as S  # noqa: E402

TH = 150


def row(cid, p, a, b):
    with av.open(str(p)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        w, h = st.codec_context.width, st.codec_context.height
        sz = (max(1, int(round(TH * w / h))), TH)
        fr = [f.to_image().resize(sz, Image.BILINEAR) for f in c.decode(video=0)]
    n = len(fr)
    idx = np.linspace(a * (n - 1), b * (n - 1), 16).round().astype(int)
    tiles = []
    for i in idx:
        im = fr[i].copy()
        ImageDraw.Draw(im).text((3, TH - 12), str(i), fill=(255, 255, 0))
        tiles.append(np.asarray(im))
    r = Image.fromarray(np.concatenate(tiles, 1))
    ImageDraw.Draw(r).text((3, 2), f"{cid} n={n}", fill=(255, 255, 0))
    return np.asarray(r)


def main():
    tag, a, b, ids = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4:]
    cl = S.clips()
    rows = [row(c, cl[c], a, b) for c in ids]
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    for k in range(0, len(rows), 8):
        Image.fromarray(np.concatenate(rows[k:k + 8], 0)).save(S.O / f"timeline_{tag}_{k // 8}.jpg", quality=80)
        print("wrote", f"timeline_{tag}_{k // 8}.jpg", flush=True)


if __name__ == "__main__":
    main()
