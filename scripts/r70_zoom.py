"""Round 70 zoom sheets: crop CASE's action region (x0 y0 x1 y1 at 1280x720) for frames 0,16,32,48,64,80,95, rows GT /
source / arms; -> runs/r70/strips/zoom_<case>.jpg. Usage: r70_zoom.py SCENE CASE x0 y0 x1 y1 ARM..."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
ER = Path("/path/to/project/runs/r70/eval_root")
FR = (0, 16, 32, 48, 64, 80, 95)
sc, case, x0, y0, x1, y1, *arms = sys.argv[1:]
box = tuple(int(v) for v in (x0, y0, x1, y1))
e = next(e for e in json.load(open(ER / "benchmark_manifest.json"))["edits"] if e["scene"] == sc and e["case_id"] == case)
rows = [("GT", ER / e["edited_video"]), ("src", ER / e["source_video"])] + [(a, ER / "predictions" / a / "videos" / sc / f"{case}.mp4") for a in arms]
import av
w = 300; h = int(w * (box[3] - box[1]) / (box[2] - box[0]))
tiles = []
for name, p in rows:
    fr = {}
    with av.open(str(p)) as c:
        for k, f in enumerate(c.decode(video=0)):
            if k in FR:
                fr[k] = f.to_image().resize((1280, 720)).crop(box).resize((w, h))
    last = fr[max(fr)]
    row = Image.new("RGB", (w * len(FR), h))
    for j, k in enumerate(FR):
        row.paste(fr.get(k, last), (j * w, 0))
    ImageDraw.Draw(row).text((3, 3), name, fill=(255, 255, 0))
    tiles.append(row)
out = Image.new("RGB", (w * len(FR), h * len(tiles)))
for i, t in enumerate(tiles):
    out.paste(t, (0, i * h))
out.save(ER.parent / "strips" / f"zoom_{case}.jpg", quality=85)
print("ok", out.size)
