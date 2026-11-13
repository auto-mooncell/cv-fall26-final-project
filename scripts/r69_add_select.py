"""Round 69 set A (pre-registered): 34 new moving-camera Perception Test train videos for adds, chosen by round 58f's
rule (camera moving, a 'table' track with an annotated box inside the 81-frame window covering >= 10 % of the frame),
excluding every video of rounds 58 and 58f; rng 6969; object from round 58's list. Writes runs/r69/add/items.json and
runs/r69/add/src/<vid>.npy in the round-52 format (R52_RUN=runs/r69/add). Usage (cosmos25 + cv headless)."""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import r58_select as S  # noqa: E402

O = S.R / "runs/r69/add"
N = 34


def main():
    d = json.load(open(S.PT / "train_annotations/all_train.json"))
    old = {v.rsplit("_", 1)[0] for r in ("r58", "r58f") for v in json.load(open(S.R / "runs" / r / "items.json"))}
    pool = []
    for vid in sorted(d):
        v = d[vid]
        if vid in old or not v["metadata"]["is_camera_moving"] or S.SPAN > v["metadata"]["num_frames"]:
            continue
        for t in (o for o in v["object_tracking"] if o["label"] == "table"):
            fi = np.asarray(t["frame_ids"])
            ok = [j for j in range(len(fi)) if fi[j] < S.SPAN and not (t.get("is_masked") and t["is_masked"][j])]
            if ok and S.area(t["bounding_boxes"][ok[0]]) >= 0.10:
                pool.append(vid)
                break
    print("candidates", len(pool), "excluded", len(old), flush=True)
    rng = random.Random(6969)
    items = {}
    (O / "src").mkdir(parents=True, exist_ok=True)
    for vid in sorted(rng.sample(pool, N)):
        key = f"{vid}_addcam"
        obj = rng.choice(S.ADDS)
        p = O / "src" / f"{key}.npy"
        if not p.exists():
            v = S.load(vid, 0)
            assert len(v) == S.NF, (vid, len(v))
            np.save(p, v)
        items[key] = {"cat": "local_add", "prompt": f"Add a {obj} on the table.", "video": f"ptest/train/{vid}.mp4",
                      "fps": 15.0, "sub": "addcam", "obj": obj, "start": 0}
        print(key, obj, flush=True)
    json.dump(items, open(O / "items.json", "w"), indent=1)


if __name__ == "__main__":
    main()
