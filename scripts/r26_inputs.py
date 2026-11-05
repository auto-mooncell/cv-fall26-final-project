"""Round 26: H3 inputs for the size ladder (venv sgr_vdn_h3: av, numpy, PIL). Per item of runs/r26/items.json:
base = runs/r25/inputs/<clip>__0/src.mp4 (960 x 544, 24 fps, 96 frames, t_e from its meta); the Qwen edit's change of
frame t24 (runs/r26/edits/<id>.png - src24[t24], 1280 x 720) is resized to the window's geometry and added to every
frame >= t_e (only frames < the H3 hold point are pinned; the ball is still left of the box there).
Out runs/r26/inputs/<id>/{none.mp4, src.mp4 (link), meta.json, prompt.txt}; prompt = the 25h neutral scene text +
one sentence naming a brown cardboard box, identical for S / M / L."""
import json
import os
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
OUT = R / "runs/r26"
SCENE2 = {
    "piq_ball_hits_nothing": "A fixed camera films a light wooden coffee table indoors in front of a yellow sofa. Two small balls rest near the back edge. An orange ball rolls on the table.",
    "piq_ball_ramp": "A fixed camera films a light wooden table indoors. A brown cardboard ramp leans on a blue block on the right side of the table. A yellow tennis ball rolls on the table.",
    "piq_ball_rolls_on_glass": "A fixed camera films a wooden table indoors against a white wall. A sheet of glass lies on the right part of the table and sticks out beyond its edge. A blue ball rolls on the table.",
    "piq_ball_train": "A fixed camera films a light wooden coffee table indoors. A grey ball, a dark ball and an orange ball are on the table, and the balls are moving.",
    "piq_roll_front_box": "A fixed camera films a light wooden table indoors with a white box standing at the back. A dark ball rolls on the table.",
    "piq_ball_hits_duck": "A fixed camera films a light wooden coffee table indoors in front of a yellow sofa. A yellow rubber duck stands on the right side of the table. A dark ball rolls on the table.",
}
OBJ = "A brown cardboard box stands on the table; it is a real, rigid object."


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def write(p, v, fps=24):
    with av.open(str(p), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = v.shape[2], v.shape[1], "yuv420p"
        s.options = {"crf": "10"}
        for f in v:
            for pk in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pk)
        for pk in s.encode():
            c.mux(pk)


def geom(x, W, H, mode):
    if mode == "resize":
        return np.asarray(Image.fromarray(x).resize((W, H), Image.BICUBIC))
    y = np.asarray(Image.fromarray(x).resize((W, round(720 * W / 1280)), Image.BICUBIC))
    pad = H - y.shape[0]
    return np.pad(y, ((pad // 2, pad - pad // 2), (0, 0), (0, 0)), mode="edge")


def main():
    items = json.load(open(OUT / "items.json"))["items"]
    for it in items:
        d = OUT / "inputs" / it["id"]
        if (d / "none.mp4").exists():
            continue
        base = R / "runs/r25/inputs" / f"{it['clip']}__0"
        src = read(base / "src.mp4")
        t_e = json.load(open(base / "meta.json"))["t_e"]
        T, H, W = src.shape[:3]
        s24 = np.load(R / "runs/r24/src24" / f"{it['clip']}.npy", mmap_mode="r")
        t24 = int(round(it["t_e"] * 24 / 30))
        best = None
        for mode in ("resize", "pad"):
            g = geom(np.asarray(s24[t24]), W, H, mode).astype(np.float32)
            for k in range(max(0, t_e - 3), min(T, t_e + 4)):
                e = np.abs(g - src[k]).mean()
                if best is None or e < best[0]:
                    best = (e, mode, k)
        err, mode, k = best
        f0 = np.asarray(s24[t24])
        ed = np.asarray(Image.open(OUT / "edits" / f"{it['id']}.png").convert("RGB"))
        delta = geom(ed, W, H, mode).astype(np.float32) - geom(f0, W, H, mode).astype(np.float32)
        none = src.copy()
        none[t_e:] = (src[t_e:].astype(np.float32) + delta).round().clip(0, 255).astype(np.uint8)
        d.mkdir(parents=True, exist_ok=True)
        write(d / "none.mp4", none)
        if not (d / "src.mp4").exists():
            os.symlink(base / "src.mp4", d / "src.mp4")
        cid = it["clip"]
        (d / "prompt.txt").write_text(SCENE2[next(b for b in SCENE2 if cid.startswith(b))] + " " + OBJ)
        json.dump({"pair": it["id"], "t_e": t_e, "frames": T, "item": it, "align": [mode, int(k), float(err)]}, open(d / "meta.json", "w"))
        print(it["id"], "t_e", t_e, "align", mode, "frame", k, f"err {err:.2f}", "changed px", int((np.abs(delta).max(-1) > 12).sum()), flush=True)


if __name__ == "__main__":
    main()
