"""Round 58: harder local edits for the Kiwi-Edit comparison, drawn from Perception Test train (CC BY 4.0,
data/ptest/raw). Three subsets of 10, one item per video, rng 58, writing runs/r58/items.json and runs/r58/src/<vid>.npy
(81 x 544 x 960 x 3) in the round-52 format, so the round-52 scripts run on them with R52_RUN=runs/r58.
  touched  static camera; remove an object that a person moves during the window (an action segment names it and its
           box centre moves >= 0.10 of the frame width inside the window). Window starts 1.5 s before the segment.
  camera   moving camera; remove an object that no action segment names inside the window. Window starts at 0.
  addcam   moving camera; add an object on the table (a 'table' track covering >= 10 % of frame 0).
Objects: a fixed list of portable classes, label unique in the video, box area 0.5-15 % of the frame at the window
start. Window: 81 frames with stride 2 from 30 fps (5.4 s, saved at 15 fps), resized to 960x544.
Usage (cosmos25 + cv headless): python r58_select.py"""
import json
import random
from pathlib import Path

import av
import numpy as np
from PIL import Image

R = Path("/path/to/project")
O = R / "runs/r58"
PT = R / "data/ptest/raw"
NF, STRIDE, W, H = 81, 2, 960, 544
SPAN = (NF - 1) * STRIDE + 1
PORT = {"book", "bottle", "cup", "glass", "box", "pen", "bowl", "shoe", "spoon", "cap", "fork", "plate", "bag", "egg",
        "jar", "remote-control", "apple", "banana", "orange", "ball", "mug", "phone", "scissors", "can", "potato", "lemon",
        "tomato", "toy", "teddy-bear", "candle", "comb", "brush", "knife", "lid", "pot", "kettle", "towel", "keys"}
MOVE = ("Lifting", "Putting", "Pushing", "Moving", "Picking", "Throwing", "Rolling", "Stacking", "Taking", "Pulling",
        "Dropping", "Turning", "Rotating", "Sliding")
ADDS = ["red apple", "blue mug", "yellow rubber duck", "small green potted plant", "white teapot"]


def box_at(o, f):
    """Nearest annotated box (normalised x0, y0, x1, y1) at source frame f, None if masked."""
    fi = np.asarray(o["frame_ids"])
    j = int(np.argmin(abs(fi - f)))
    if o.get("is_masked") and o["is_masked"][j]:
        return None
    return o["bounding_boxes"][j]


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def objs(v):
    labs = [o["label"] for o in v["object_tracking"]]
    return [o for o in v["object_tracking"] if o["label"] in PORT and labs.count(o["label"]) == 1]


def cands(d):
    out = {"touched": [], "camera": [], "addcam": []}
    for vid in sorted(d):
        v = d[vid]
        n = v["metadata"]["num_frames"]
        cam = v["metadata"]["is_camera_moving"]
        acts = v.get("action_localisation", [])
        if not cam:
            for o in objs(v):
                for a in acts:
                    if int(o["id"]) not in a.get("parent_objects", []) or not a["label"].startswith(MOVE):
                        continue
                    s = max(0, a["frame_ids"][0] - 45)
                    if s + SPAN > n:
                        continue
                    b0, b1 = box_at(o, s), box_at(o, s + SPAN - 1)
                    if b0 is None or b1 is None or not 0.005 <= area(b0) <= 0.15:
                        continue
                    if abs((b0[0] + b0[2]) / 2 - (b1[0] + b1[2]) / 2) < 0.10:
                        continue
                    out["touched"].append((vid, o["label"], s))
                    break
        else:
            if SPAN > n:
                continue
            for o in objs(v):
                b0 = box_at(o, 0)
                if b0 is None or not 0.005 <= area(b0) <= 0.15:
                    continue
                if any(int(o["id"]) in a.get("parent_objects", []) and a["frame_ids"][0] < SPAN for a in acts):
                    continue
                out["camera"].append((vid, o["label"], 0))
                break
            t = [o for o in v["object_tracking"] if o["label"] == "table"]
            if t and (b := box_at(t[0], 0)) is not None and area(b) >= 0.10:
                out["addcam"].append((vid, "table", 0))
    return out


def load(vid, s):
    p = PT / "train_videos/videos" / f"{vid}.mp4"
    fr = []
    with av.open(str(p)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i >= s + SPAN:
                break
            if i >= s and (i - s) % STRIDE == 0:
                fr.append(f.to_image())
    w, h = fr[0].size
    cw = min(w, h * W / H)
    ch = cw * H / W
    x0, y0 = (w - cw) / 2, (h - ch) / 2
    return np.stack([np.asarray(f.convert("RGB").resize((W, H), Image.BICUBIC, box=(x0, y0, x0 + cw, y0 + ch)))
                     for f in fr])


def main():
    d = json.load(open(PT / "train_annotations/all_train.json"))
    c = cands(d)
    print({k: len(x) for k, x in c.items()}, flush=True)
    rng = random.Random(58)
    used, items = set(), {}
    (O / "src").mkdir(parents=True, exist_ok=True)
    for sub in ("touched", "camera", "addcam"):
        pool = [x for x in c[sub] if x[0] not in used]
        for vid, lab, s in sorted(rng.sample(pool, 10)):
            used.add(vid)
            key = f"{vid}_{sub}"
            if sub == "addcam":
                obj = rng.choice(ADDS)
                cat, prompt = "local_add", f"Add a {obj} on the table."
            else:
                obj = lab.replace("-", " ")
                cat, prompt = "local_remove", f"Remove the {obj} from the video."
            v = load(vid, s)
            assert len(v) == NF, (vid, len(v))
            np.save(O / "src" / f"{key}.npy", v)
            items[key] = {"cat": cat, "prompt": prompt, "video": f"ptest/train/{vid}.mp4", "fps": 15.0, "sub": sub,
                          "obj": obj, "start": s}
            print(key, prompt, s, flush=True)
    json.dump(items, open(O / "items.json", "w"), indent=1)


if __name__ == "__main__":
    main()
