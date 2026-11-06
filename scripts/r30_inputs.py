"""Round 30 set P (venv sgr_vdn_h3): 24 Perception Test 'launch' clips (CC BY 4.0, static camera), one per source video,
moving objects spread over labels (round robin over the launched-object label, fixed seed). t = launch onset + 4 source
frames; window = 96 frames at 24 fps from source frame t - 10 (the round-28 convention: 12 pinned frames end at ~t + 4).
Out runs/r30/inputs_p/P_<id>/{src.mp4, none.mp4 -> src.mp4, meta.json, prompt.txt} at 960 x 544, and runs/r30/check_P.jpg."""
import collections
import json
import os
import random
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
D = R / "data/real_ptest"
O = R / "runs/r30"
N, T_E = 96, 8


def write(p, v, fps=24):
    with av.open(str(p), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = v.shape[2], v.shape[1], "yuv420p"
        st.options = {"crf": "10"}
        for f in v:
            for pk in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


def name(s):
    return s.replace("-", " ").replace("_", " ")


def main():
    clips = json.load(open(D / "manifest.json"))["clips"]
    ok = []
    for c in clips:
        t = c["t_launch"][0] + 4
        if t - 10 < 0 or c["num_frames"] < t + 100 or c["t_launch"][1] - c["t_launch"][0] < 6:
            continue
        ok.append(c)
    rnd = random.Random(30)
    rnd.shuffle(ok)
    by = collections.defaultdict(list)
    for c in ok:
        by[c["moving_objects"].replace("launched ", "")].append(c)
    labels = sorted(by, key=lambda k: -len(by[k]))
    chosen, vids = [], set()
    while len(chosen) < 24 and any(by.values()):
        for lab in labels:
            while by[lab]:
                c = by[lab].pop()
                v = c["id"].rsplit("_", 1)[0]
                if v not in vids:
                    chosen.append(c)
                    vids.add(v)
                    break
            if len(chosen) == 24:
                break
    rows = []
    for c in chosen:
        t = c["t_launch"][0] + 4
        with av.open(str(D / c["clip"])) as f:
            fr = [x.to_ndarray(format="rgb24", width=960, height=544) for x in f.decode(video=0)]
        idx = np.clip(np.round(t - 10 + np.arange(N) * 30 / 24).astype(int), 0, len(fr) - 1)
        v = np.stack([fr[i] for i in idx])
        d = O / "inputs_p" / f"P_{c['id']}"
        d.mkdir(parents=True, exist_ok=True)
        write(d / "src.mp4", v)
        if not (d / "none.mp4").exists():
            os.symlink(d / "src.mp4", d / "none.mp4")
        mov = name(c["moving_objects"].replace("launched ", ""))
        static = list(dict.fromkeys(name(s["label"]) for s in c["seeds"] if not s.get("launched")))[:5]
        art = lambda w: ("an " if w[0] in "aeiou" else "a ") + w  # noqa: E731
        prompt = f"A fixed camera films an indoor scene with a person's hand. {art(mov).capitalize()} moves across the surface."
        if static:
            prompt += " " + ", ".join(art(s) for s in static).capitalize() + (" are" if len(static) > 1 else " is") + " also in the scene."
        (d / "prompt.txt").write_text(prompt)
        json.dump({"pair": d.name, "t_e": T_E, "frames": N, "clip": c["clip"], "t_src30": t, "t_launch": c["t_launch"],
                   "moving": mov, "static": static, "padded_frames": int((idx == len(fr) - 1).sum() - 1),
                   "source": "Perception Test (Google DeepMind), CC BY 4.0"}, open(d / "meta.json", "w"))
        rows.append((d.name, np.concatenate([np.asarray(Image.fromarray(v[k]).resize((320, 180))) for k in (0, 6, 11, 24, 48, 95)], 1)))
        print(d.name, mov, "t", t, "frames", c["num_frames"], prompt, flush=True)
    im = Image.fromarray(np.concatenate([r for _, r in rows], 0))
    dr = ImageDraw.Draw(im)
    for i, (n, _) in enumerate(rows):
        dr.rectangle([0, i * 180, 7 * len(n) + 8, i * 180 + 13], fill=(0, 0, 0))
        dr.text((3, i * 180 + 1), n + "  frames 0 6 11(pinned end) | 24 48 95", fill=(255, 255, 0))
    im.save(O / "check_P.jpg", quality=80)


if __name__ == "__main__":
    main()
