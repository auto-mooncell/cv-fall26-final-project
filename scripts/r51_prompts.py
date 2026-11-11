"""Round 51a tracking prompts and test type per edit, written from the frame-11 grids (runs/r51/grids) before any
baseline output was viewed. Hints are frame-11 pixel positions in 960x544; round-50a hints are the round-49 ones mapped
through each window's known camera path (as r50_items did for the boxes). Objects:
  key      the object whose motion decides the outcome (tracked in every clip)
  removed  removals: the removed object, tracked in the ORIGINAL only (its track masks the removal for VACE / VOID)
  anchor   inserts: the added object (hint = centre of the edit mask), tracked in every clip
Tests: TRAJ (same as the original), NOTOUCH (TRAJ and the added object is never touched), CONTACT (any contact with the
added object counts; round-49 IB2on rule), STOP (contact, then stops / bounces back, anchor stays), ENTER (the key
object reaches the vacated region), STILL (the key object, beyond the gap / block, never moves). -> runs/r51/prompts.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402
import r50_frames as F  # noqa: E402

P49 = {
    "P141rm": ("ENTER", ("white box", (850, 35)), ("brown book", (741, 317))),
    "P141null": ("TRAJ", ("brown book", (742, 315)), ("yellow book", (907, 500))),
    "P130rm": ("ENTER", ("wooden plank", None), ("cardboard box", None)),
    "P40null": ("TRAJ", ("paper towel roll", (545, 232)), ("milk carton", None)),
    "IB2on": ("CONTACT", ("grey ball", (478, 105)), None),
    "IM4on": ("STOP", ("blue ball", (475, 192)), None),
    "MC0on": ("STOP", ("red soda can", (130, 146)), None),
    "IB5off": ("NOTOUCH", ("grey ball", (511, 318)), None),
    "MC2off": ("NOTOUCH", ("red soda can", (156, 148)), None),
}
P50B = {
    "T3rm": ("ENTER", ("green egg", (580, 220)), ("blue tunnel", (880, 475))),
    "D4rm": ("STILL", ("small red domino", (820, 322)), ("small red dominoes", (685, 326))),
    "C6null": ("TRAJ", ("glass ball", (251, 137)), ("metal pan", (870, 450))),
    "T3null": ("TRAJ", ("green egg", (580, 220)), ("toy tree", (150, 288))),
    "C6on": ("STOP", ("glass ball", (251, 137)), None),
    "T3on": ("STOP", ("green egg", (580, 220)), None),
    "D4on": ("STILL", ("small red domino", (810, 318)), None),
    "C6off": ("NOTOUCH", ("glass ball", (251, 137)), None),
    "T3off": ("NOTOUCH", ("green egg", (580, 220)), None),
}
ANCHOR = {"box": "cardboard box", "block": "wooden block", "mug": "white mug"}


def main():
    import numpy as np
    out = {}
    for i, v in C.items().items():
        rnd, it = v["round"], v["item"]
        test, key, rem = (P50B if rnd == "r50b" else P49)[it]
        cam = json.load(open(C.R / v["src"] / "cam.json")) if rnd == "r50" else None

        def hint(h):
            if h is None:
                return None
            return [round(float(a), 1) for a in (F.to_frame(cam, 11, *h) if cam else h)]
        e = {"test": test, "kind": v["kind"], "side": v["side"],
             "key": {"text": key[0], "hint": hint(key[1])}}
        if v["kind"] == "remove":
            b = v["box"]
            e["removed"] = {"text": rem[0], "hint": hint(rem[1]) or [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]}
            e["vacated_box"] = b
        else:
            m = C.edit_masks(v, dil=0)[11]
            ys, xs = np.nonzero(m)
            e["anchor"] = {"text": ANCHOR.get(v.get("type"), "wooden block"),
                           "hint": [float(xs.mean()), float(ys.mean())]}
            e["anchor_box"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        out[i] = e
        print(i, json.dumps(e)[:200], flush=True)
    json.dump(out, open(C.O / "prompts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
