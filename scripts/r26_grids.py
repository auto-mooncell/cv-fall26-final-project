"""Round 26 grids (venv sgr_vdn_h3): per clip, runs/r26/grids/<clip>.mp4 = 3 rows (S / M / L) x 4 columns (source,
input = real clip + Qwen box from t on, H3 s42, H3 s2), 640 x 360 cells, 24 fps; red border from t_e on. And
runs/r26/strips/<clip>.jpg: rows source, S42, S2, M42, M2, L42, L2; columns frames t_e + (0, 8, 16, 24, 36, 52, 72, 87-t_e)."""
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r26"
CW, CH = 640, 360


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def fit(v, T):
    v = np.stack([np.asarray(Image.fromarray(x).resize((CW, CH), Image.BILINEAR)) for x in v])
    if len(v) < T:
        v = np.concatenate([v, np.repeat(v[-1:], T - len(v), 0)])
    return v[:T]


def lab(f, text, red):
    im = Image.fromarray(f)
    d = ImageDraw.Draw(im)
    if red:
        d.rectangle([0, 0, CW - 1, CH - 1], outline=(255, 0, 0), width=4)
    d.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 255))
    return np.asarray(im)


def write(p, v, fps=24):
    with av.open(str(p), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = v.shape[2], v.shape[1], "yuv420p"
        s.options = {"crf": "18"}
        for f in v:
            for pk in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pk)
        for pk in s.encode():
            c.mux(pk)


def main():
    items = json.load(open(O / "items.json"))["items"]
    names = []
    for it in items:
        n = it["id"].rsplit("_", 1)[0]
        if n not in names:
            names.append(n)
    (O / "grids").mkdir(exist_ok=True)
    (O / "strips").mkdir(exist_ok=True)
    for n in names:
        rows, strip = [], []
        T = 96
        src = None
        for sz in "SML":
            d = O / "inputs" / f"{n}_{sz}"
            meta = json.load(open(d / "meta.json"))
            t_e = meta["t_e"]
            if src is None:
                src = fit(read(d / "src.mp4"), T)
            inp = fit(read(d / "none.mp4"), T)
            cells = [(src, "source"), (inp, f"{sz}: input (box pasted from t)")]
            for s in (42, 2):
                p = O / "h3" / f"{n}_{sz}__f3_s{s}.npz"
                if p.exists():
                    g = fit(np.load(p)["gen"], T)
                else:
                    g = np.full((T, CH, CW, 3), 90, np.uint8)
                cells.append((g, f"{sz}: H3 seed {s}" + ("" if p.exists() else " (not run)")))
            rows.append(np.stack([np.concatenate([lab(c[k], t, k >= t_e and j > 0) for j, (c, t) in enumerate(cells)], 1)
                                  for k in range(T)]))
            strip += [(cells[2][0], f"{sz} s42"), (cells[3][0], f"{sz} s2")]
        write(O / "grids" / f"{n}.mp4", np.concatenate(rows, 1))
        ts = [t_e + k for k in (0, 8, 16, 24, 36, 52, 72)] + [T - 1]
        sw, sh = 320, 180
        im = Image.new("RGB", (sw * len(ts), sh * 7))
        for r, (v, t) in enumerate([(src, "source")] + strip):
            for c, k in enumerate(ts):
                im.paste(Image.fromarray(v[k]).resize((sw, sh)), (c * sw, r * sh))
            ImageDraw.Draw(im).text((4, r * sh + 4), t, fill=(255, 255, 0))
        for c, k in enumerate(ts):
            ImageDraw.Draw(im).text((c * sw + 4, 4 + 14), f"f{k}", fill=(255, 255, 0))
        im.save(O / "strips" / f"{n}.jpg", quality=85)
        print(n, "ok", flush=True)


if __name__ == "__main__":
    main()
