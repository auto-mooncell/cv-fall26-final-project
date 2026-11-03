"""Contact sheets of candidate real clips for round 24: frames 0, t_e, t_contact, mid, end; ADD positions drawn."""
import json, sys
import numpy as np
import imageio.v3 as iio
from PIL import Image, ImageDraw
R = "/path/to/project/data/real_eval"
IDS = sys.argv[2].split(",")
out = sys.argv[1]
m = {c["id"]: c for c in json.load(open(f"{R}/manifest.json"))["clips"]}
rows = []
for cid in IDS:
    c = m[cid]
    v = iio.imread(f"{R}/clips/{cid}.mp4")
    iv = c["interventions"][0]
    te, tc = iv["t_e"], iv.get("t_contact_est", iv["t_e"] + 10)
    ks = [0, te, tc, (tc + len(v)) // 2, len(v) - 1]
    cells = []
    for k in ks:
        im = Image.fromarray(v[min(k, len(v) - 1)]).resize((384, 216))
        d = ImageDraw.Draw(im)
        for j, i in enumerate(c["interventions"]):
            x, y = i["position_xy"]; s = 384 / 1280
            d.rectangle([x * s - 8, y * s - 8, x * s + 8, y * s + 8], outline=(255, 0, 0) if j == 0 else (0, 255, 255), width=2)
        d.text((4, 4), f"{cid[:22]} f{k}", fill=(255, 255, 0))
        cells.append(im)
    row = Image.new("RGB", (384 * 5, 216)); [row.paste(im, (384 * i, 0)) for i, im in enumerate(cells)]
    rows.append(row)
S = Image.new("RGB", (384 * 5, 216 * len(rows))); [S.paste(r, (0, 216 * i)) for i, r in enumerate(rows)]
S.save(out, quality=85)
for cid in IDS:
    c = m[cid]
    print(cid, "|", c["moving_objects"][:200], "|", [(i["type"], i["position_xy"], i["t_e"], i.get("t_contact_est"), i["expected_consequence"][:90]) for i in c["interventions"]])
