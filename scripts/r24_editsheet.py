"""Round 24: review sheet of the edited frames: per item, original frame t (with region box) | pasted edit | crop of
original | crop of edit (region dilated 2x). Out: runs/r24/edit_sheet_{k}.jpg, 6 items per sheet."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project/runs/r24")
spec = json.load(open(R / "items.json"))
items = [i for i in spec["items"] if (R / "edits" / f"{i['id']}.png").exists()]
rows = []
for it in items:
    src = np.load(R / "src24" / f"{it['clip']}.npy", mmap_mode="r")
    t = int(round(it["t_e"] * 24 / 30))
    o = Image.fromarray(np.array(src[t])); e = Image.open(R / "edits" / f"{it['id']}.png").convert("RGB")
    x0, y0, x1, y1 = it["region"]; cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 2.2, (y1 - y0) * 2.2
    box = tuple(int(v) for v in (max(0, cx - w / 2), max(0, cy - h / 2), min(1280, cx + w / 2), min(720, cy + h / 2)))
    ob = o.copy(); ImageDraw.Draw(ob).rectangle(it["region"], outline=(255, 0, 0), width=3)
    cells = [ob.resize((480, 270)), e.resize((480, 270)), o.crop(box).resize((300, 270)), e.crop(box).resize((300, 270))]
    row = Image.new("RGB", (1560, 290), (20, 20, 20)); x = 0
    for c in cells:
        row.paste(c, (x, 20)); x += c.width
    ImageDraw.Draw(row).text((4, 4), f"{it['id']}  ({it['op']})  t24={t}", fill=(255, 255, 0))
    rows.append(row)
for k in range(0, len(rows), 6):
    S = Image.new("RGB", (1560, 290 * len(rows[k:k + 6])))
    for j, r in enumerate(rows[k:k + 6]):
        S.paste(r, (0, 290 * j))
    S.save(R / f"edit_sheet_{k // 6}.jpg", quality=88)
print(len(rows), "items")
