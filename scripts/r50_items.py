"""Round 50a items: the 9 round-49 items unchanged except (1) the source is the moving-camera window runs/r50/src/<win>,
(2) every box is mapped into the new frame 11 with that window's camera path, (3) the state line says the camera moves
("A fixed camera films" -> "A handheld camera, panning slowly, films"). Edit prompts, words and expected outcomes are
the round-49 ones. -> runs/r50/items.json. Usage (venv cosmos25): python -I r50_items.py"""
import json
import sys
from pathlib import Path

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r50_frames as F  # noqa: E402

FIXED, MOVING = "A fixed camera films", "A handheld camera, panning slowly, films"
items = json.load(open(R / "runs/r49/items.json"))
out = {}
for it, v in items.items():
    w = v["src"].split("/")[-1]
    cam = json.load(open(R / "runs/r50/src" / w / "cam.json"))
    x0, y0 = F.to_frame(cam, 11, *v["box"][:2])
    x1, y1 = F.to_frame(cam, 11, *v["box"][2:])
    b = [int(round(max(0, x0))), int(round(max(0, y0))), int(round(min(960, x1))), int(round(min(544, y1)))]
    assert v["state"].startswith(FIXED), it
    out[it] = dict(v, src=f"runs/r50/src/{w}", box=b, box_r49=v["box"], state=MOVING + v["state"][len(FIXED):])
    print(it, v["box"], "->", b)
json.dump(out, open(R / "runs/r50/items.json", "w"), indent=1)
