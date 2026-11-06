"""Round 30 set P read (controllability): per clip rows = real input/future, neutral control s42 / s2, VP (neutral + VLM
outcome sentence) s42 / s2, then a text line with the VP sentence. Frames 0 11 20 32 48 64 80 95. 4 clips per sheet ->
runs/r30/vpsheets/v<k>.jpg"""
import textwrap
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r30"
KS = (0, 11, 20, 32, 48, 64, 80, 95)
W, H = 260, 146


def read(p):
    with av.open(str(p)) as c:
        return [f.to_ndarray(format="rgb24", width=W, height=H) for f in c.decode(video=0)]


def row(v, lab):
    cells = []
    for k in KS:
        x = v[min(k, len(v) - 1)] if v is not None else np.zeros((H, W, 3), np.uint8)
        cells.append(np.asarray(Image.fromarray(x).resize((W, H))))
    im = Image.fromarray(np.concatenate(cells, 1))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 7 * len(lab) + 8, 13], fill=(0, 0, 0))
    d.text((3, 1), lab, fill=(255, 255, 0))
    return np.asarray(im)


def text_row(t, width):
    im = Image.new("RGB", (width, 40), (20, 20, 20))
    ImageDraw.Draw(im).multiline_text((4, 2), textwrap.fill(t, 300), fill=(0, 255, 255))
    return np.asarray(im)


def main():
    (O / "vpsheets").mkdir(exist_ok=True)
    clips = sorted(p.name for p in (O / "inputs_vp").iterdir())
    blocks = []
    for c in clips:
        rows = [row(read(O / "inputs_vp" / c / "src.mp4"), f"{c} real")]
        for arm, lab in (("h3_p", "control"), ("h3_vp", "VP")):
            for s in (42, 2):
                f = O / arm / f"{c}__f3_s{s}.npz"
                rows.append(row(np.load(f)["gen"] if f.exists() else None, f"{lab} s{s}" + ("" if f.exists() else " MISSING")))
        neutral = (O / "inputs_p" / c / "prompt.txt").read_text().strip()
        vp = (O / "inputs_vp" / c / "prompt.txt").read_text().strip()
        sent = vp[len(neutral):].strip() if vp.startswith(neutral) else vp
        rows.append(text_row(f"{c} VP sentence: {sent}", rows[0].shape[1]))
        blocks.append(np.concatenate(rows, 0))
    for k in range(0, len(blocks), 4):
        Image.fromarray(np.concatenate(blocks[k:k + 4], 0)).save(O / "vpsheets" / f"v{k // 4}.jpg", quality=80)
    print(len(blocks))


if __name__ == "__main__":
    main()
