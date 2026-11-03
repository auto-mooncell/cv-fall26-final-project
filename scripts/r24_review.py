"""Round 24 blind review. Per edit item a 2x2 grid of 640x360 panels at 24 fps: top row the real clip
(SOURCE) and the edited frame t (still); bottom row A and B = the hist / frame continuations in a per-item random order
(md5-seeded). Per clip one null video: SOURCE | H3 continuation of the unedited clip. A red "GEN ->" tag marks frames
from t on. Writes runs/r24/review/{videos/*.mp4, index.html, items.json} and runs/r24/review_key.json (not for the rater).
Usage (python with PyAV + imageio, e.g. /share/apps/anaconda3/2025.06/bin/python): r24_review.py"""
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = Path("/path/to/project/runs/r24")
OUT = R / "review"
W, H = 640, 360
try:  # the cluster has no CJK font, so video labels are ASCII; the page explains them in Chinese
    FONT = ImageFont.truetype("DejaVuSans.ttf", 20)
except OSError:
    FONT = ImageFont.load_default()


def panel(fr, label, gen=False):
    im = Image.fromarray(np.asarray(fr)).convert("RGB").resize((W, H))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 13 * len(label), 30], fill=(0, 0, 0))
    d.text((5, 3), label, fill=(255, 255, 255), font=FONT)
    if gen:
        d.rectangle([W - 92, 0, W, 30], fill=(200, 0, 0))
        d.text((W - 86, 3), "GEN ->", fill=(255, 255, 255), font=FONT)
    return np.asarray(im)


def write_mp4(path, frames, fps=24):
    """PyAV directly (imageio's pyav plugin fails here: 'Cannot change width after codec is open')."""
    with av.open(str(path), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        st.options = {"crf": "20"}
        for f in frames:
            for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


def grid(rows):
    return np.concatenate([np.concatenate(r, 1) for r in rows], 0)


def main():
    spec = json.load(open(R / "items.json"))
    (OUT / "videos").mkdir(parents=True, exist_ok=True)
    items, key = [], {}
    for it in spec["items"]:
        a, b = R / "gen" / f"{it['id']}__hist_s42.npz", R / "gen" / f"{it['id']}__frame_s42.npz"
        if not (a.exists() and b.exists()):
            print("skip (missing)", it["id"])
            continue
        src = np.load(R / "src24" / f"{it['clip']}.npy", mmap_mode="r")
        t = int(round(it["t_e"] * 24 / 30))
        edited = np.asarray(Image.open(R / "edits" / f"{it['id']}.png").convert("RGB"))
        arms = {"hist": np.load(a)["gen"], "frame": np.load(b)["gen"]}
        order = ["hist", "frame"] if int(hashlib.md5(it["id"].encode()).hexdigest(), 16) % 2 == 0 else ["frame", "hist"]
        key[it["id"]] = dict(zip("AB", order))
        T = min(len(src), *(len(v) for v in arms.values()))
        frames = []
        for f in range(T):
            g = f >= t
            frames.append(grid([[panel(src[f], "SOURCE"), panel(edited, f"edited frame t ({it['op']})")],
                                [panel(arms[order[0]][f], "A", g), panel(arms[order[1]][f], "B", g)]]))
        write_mp4(OUT / "videos" / f"{it['id']}.mp4", frames)
        items.append({"id": it["id"], "kind": "edit", "op": it["op"], "edit": it["edit"]})
        print(it["id"], key[it["id"]], flush=True)
    seen = set()
    for it in spec["items"]:
        c = it["clip"]
        p = R / "gen" / f"null__{c}__null_s42.npz"
        if c in seen or not p.exists():
            continue
        seen.add(c)
        src = np.load(R / "src24" / f"{c}.npy", mmap_mode="r")
        g = np.load(p)["gen"]
        t = int(round(it["t_e"] * 24 / 30))
        frames = [grid([[panel(src[f], "SOURCE"), panel(g[f], "continuation (no edit)", f >= t)]]) for f in range(min(len(src), len(g)))]
        write_mp4(OUT / "videos" / f"null__{c}.mp4", frames)
        items.append({"id": f"null__{c}", "kind": "null", "op": "null", "edit": ""})
        print("null", c, flush=True)
    json.dump(items, open(OUT / "items.json", "w"), ensure_ascii=False, indent=1)
    json.dump(key, open(R / "review_key.json", "w"), indent=1)
    html = (Path(__file__).parent / "r24_review_template.html").read_text(encoding="utf-8")
    (OUT / "index.html").write_text(html.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
    print(len(items), "items")


if __name__ == "__main__":
    main()
