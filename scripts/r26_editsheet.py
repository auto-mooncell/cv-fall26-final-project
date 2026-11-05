import json
from pathlib import Path
from PIL import Image, ImageDraw
O = Path("/path/to/project/runs/r26")
it = json.load(open(O / "items.json"))["items"]
names = sorted({i["id"].rsplit("_", 1)[0] for i in it}, key=lambda n: [i["id"] for i in it].index(n + "_S"))
cw, ch = 480, 300
g = Image.new("RGB", (cw * 3, ch * len(names)), (40, 40, 40))
for r, n in enumerate(names):
    L = next(i for i in it if i["id"] == n + "_L")["region"]
    cx, cy = (L[0] + L[2]) / 2, (L[1] + L[3]) / 2
    box = (int(cx - 320), int(cy - 200), int(cx + 320), int(cy + 200))
    for c, sz in enumerate("SML"):
        p = O / "edits" / f"{n}_{sz}.png"
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB").crop(box).resize((cw, ch))
        ImageDraw.Draw(im).text((6, 6), f"{n} {sz}", fill=(255, 255, 0))
        g.paste(im, (c * cw, r * ch))
g.save(O / "edit_sheet.jpg", quality=88)
print("ok")
