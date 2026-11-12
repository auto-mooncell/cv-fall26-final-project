"""Round 58f (fresh add set for the round-58e confirmation): 30 moving-camera Perception Test train videos (CC BY 4.0)
with a table, none used in round 58; the add selection is fixed as round 58 asked: the 'table' track must have an
annotated box inside the 81-frame window (not only the nearest one) covering >= 10 % of the frame. Object drawn from
round 58's list, rng 5858. Writes runs/r58f/items.json and runs/r58f/src/<vid>.npy in the round-52 format
(R52_RUN=runs/r58f). Usage (cosmos25 + cv headless)."""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import r58_select as S  # noqa: E402

O = S.R / "runs/r58f"


def main():
    d = json.load(open(S.PT / "train_annotations/all_train.json"))
    old = {v.rsplit("_", 1)[0] for v in json.load(open(S.R / "runs/r58/items.json"))}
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
    print("candidates", len(pool), flush=True)
    rng = random.Random(5858)
    items = {}
    (O / "src").mkdir(parents=True, exist_ok=True)
    for vid in sorted(rng.sample(pool, 30)):
        key = f"{vid}_addcam"
        obj = rng.choice(S.ADDS)
        v = S.load(vid, 0)
        assert len(v) == S.NF, (vid, len(v))
        np.save(O / "src" / f"{key}.npy", v)
        items[key] = {"cat": "local_add", "prompt": f"Add a {obj} on the table.", "video": f"ptest/train/{vid}.mp4",
                      "fps": 15.0, "sub": "addcam", "obj": obj, "start": 0}
        print(key, obj, flush=True)
    json.dump(items, open(O / "items.json", "w"), indent=1)


if __name__ == "__main__":
    main()
