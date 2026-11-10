"""Round 50a source windows (no GPU): the round-49 windows re-cut from the original source videos with a moving crop
(slow pan + slow zoom + hand shake), so the content and the real outcome are unchanged but the camera moves.
Camera path per window, in round-49 output coordinates (960x544): window centre (cx, cy) and scale s (window width =
960 s), seeded per window. -> runs/r50/src/<win>/{src.mp4, cam.json}, runs/r50/win_strips.jpg
Usage (venv cosmos25): python -I r50_frames.py"""
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r50"
sys.path.insert(0, str(R / "scripts"))
import r30_inputs as R30  # noqa: E402  (write)

WINS = ["P40", "P141", "P130", "IB2", "IB5", "IM4", "MC0", "MC2"]


def path(seed, n=96):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 24.0
    s0, s1 = (0.86, 0.80) if rng.random() < 0.5 else (0.80, 0.86)      # slow zoom in or out
    s = np.linspace(s0, s1, n)
    dx, dy = rng.choice([-1, 1]), rng.uniform(-0.4, 0.4)
    shake = lambda: sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))       # noqa: E731
                        for a, f in ((3.0, 0.7), (2.0, 1.6), (1.0, 3.1)))
    mx, my = 480 * (1 - s), 272 * (1 - s)                                   # room for the window centre
    ox, oy = rng.uniform(-1.1, 1.1, 2)                                    # where the pan is centred
    cx = 480 + (ox + dx * np.linspace(-0.6, 0.6, n)) * mx + shake()
    cy = 272 + (oy + dy * np.linspace(-0.6, 0.6, n)) * my + shake()
    e = 0.01                                                                # keep the crop inside the source
    return np.clip(cx, 480 * s + e, 960 - 480 * s - e), np.clip(cy, 272 * s + e, 544 - 272 * s - e), s


def main():
    strips = []
    for j, w in enumerate(WINS):
        m = json.load(open(R / "runs/r49/src" / w / "meta.json"))
        x0, y0, W = m["crop"]
        k = W / 960.0                                                       # source px per base px
        with av.open(m["path"]) as c:
            st = c.streams.video[0]
            st.thread_type = "AUTO"
            need = set(m["src_frames"])
            fr = {i: f.to_image() for i, f in enumerate(c.decode(video=0)) if i in need}
        boxes = [v["box"] for v in json.load(open(R / "runs/r49/items.json")).values() if v["src"].endswith("/" + w)]
        for tr in range(200):                     # first path that keeps every edited box in view in frames 0-11
            cx, cy, s = path(5000 + j + 100 * tr)
            cam = {"cx": cx, "cy": cy, "s": s}
            if all(visible(cam, i, bx) >= 0.85 for i in range(12) for bx in boxes):
                break
        else:
            raise SystemExit(f"{w}: no camera path keeps the boxes in view")
        out = []
        for i, si in enumerate(m["src_frames"]):
            l, t = x0 + (cx[i] - 480 * s[i]) * k, y0 + (cy[i] - 272 * s[i]) * k
            iw, ih = fr[si].size                                            # the round-49 crop can overhang the
            l = max(0.0, min(l, iw - 960 * s[i] * k))                       # source by a few px (IRIS: 2176 > 2160)
            t = max(0.0, min(t, ih - 544 * s[i] * k))
            out.append(np.asarray(fr[si].resize((960, 544), Image.BICUBIC, box=(l, t, l + 960 * s[i] * k,
                                                                                    t + 544 * s[i] * k))))
        v = np.stack(out)
        d = O / "src" / w
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "src.mp4", v)
        json.dump({"from": f"runs/r49/src/{w}", "path_try": tr, "cx": cx.round(3).tolist(), "cy": cy.round(3).tolist(),
                   "s": s.round(5).tolist()}, open(d / "cam.json", "w"))
        st = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[i]).resize((240, 136)))
                                             for i in (0, 11, 24, 40, 56, 72, 95)], 1))
        ImageDraw.Draw(st).text((3, 2), w, fill=(255, 255, 0))
        strips.append(np.asarray(st))
        print(w, "try", tr, "pan", round(float(cx[-1] - cx[0]), 1), "zoom", round(float(s[0]), 2), "->", round(float(s[-1]), 2),
              flush=True)
    Image.fromarray(np.concatenate(strips, 0)).save(O / "win_strips.jpg", quality=85)


def visible(cam, k, bx):
    """fraction of an edited box (round-49 coords, already inside the round-49 frame) still in view at frame k"""
    a0, b0 = to_frame(cam, k, bx[0], bx[1])
    a1, b1 = to_frame(cam, k, bx[2], bx[3])
    inter = max(0, min(a1, 960) - max(a0, 0)) * max(0, min(b1, 544) - max(b0, 0))
    return inter / ((a1 - a0) * (b1 - b0))


def to_frame(cam, k, x, y):
    """round-49 base coords -> round-50 frame k coords"""
    s = cam["s"][k]
    return (x - (cam["cx"][k] - 480 * s)) / s, (y - (cam["cy"][k] - 272 * s)) / s


if __name__ == "__main__":
    main()
