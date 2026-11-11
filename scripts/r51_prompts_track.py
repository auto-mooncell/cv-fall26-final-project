"""Round 51a: add direct SAM 2 prompts ("track") to runs/r51/prompts.json, replacing GroundingDINO text boxes, which
picked the wrong object for removed objects (T3rm's tunnel -> the track; P141rm / P40null / D4rm not found). Written
before any baseline output was viewed.
  key      positive point at the frame-11 hint (the moving object)
  removed  the vacated box at frame 11 (original only)
  anchor   the added object's box at frame 11 (edited clips only)
Exceptions, decided from the grids: P130rm (the plank enters after frame 11) and P141rm (in round 50a the falling box is
outside the frame at 11) use test REGION (the vacated box, mapped into the last frame, changes from frame 11: something
landed there) with no key track; the domino items track the standing line beyond the gap / block as a box."""
import json
from pathlib import Path

O = Path("/path/to/project/runs/r51")
p = json.load(open(O / "prompts.json"))
D4 = {"r50b_D4rm": [745, 300, 900, 345], "r50b_D4on": [728, 300, 900, 345]}
for i, e in p.items():
    tr = {}
    it = i.split("_", 1)[1]
    if it in ("P130rm", "P141rm"):
        e["test"] = "REGION"
    elif i in D4:
        tr["key"] = {"box": D4[i], "frame": 11}
    else:
        tr["key"] = {"point": e["key"]["hint"], "frame": 11}
    if "vacated_box" in e:
        tr["removed"] = {"box": e["vacated_box"], "frame": 11}
    if "anchor_box" in e:
        tr["anchor"] = {"box": e["anchor_box"], "frame": 11}
    e["track"] = tr
    print(i, e["test"], json.dumps(tr))
json.dump(p, open(O / "prompts.json", "w"), indent=1)
