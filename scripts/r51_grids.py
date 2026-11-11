"""Round 51a annotation aid: per edit, the edited frame 11 (input) with a 50 px grid, and the original at frames 11 / 40 /
70 / 95 (to see which object moves), -> runs/r51/grids/<id>.jpg"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

out = C.O / "grids"
out.mkdir(parents=True, exist_ok=True)
for i, v in C.items().items():
    n, s = C.none(v), C.src(v)
    im = Image.fromarray(n[11])
    d = ImageDraw.Draw(im)
    for x in range(0, 960, 50):
        d.line([(x, 0), (x, 544)], fill=(255, 255, 0) if x % 100 == 0 else (0, 200, 200), width=1)
        d.text((x + 2, 2), str(x), fill=(255, 0, 0))
    for y in range(0, 544, 50):
        d.line([(0, y), (960, y)], fill=(255, 255, 0) if y % 100 == 0 else (0, 200, 200), width=1)
        d.text((2, y + 2), str(y), fill=(255, 0, 0))
    d.text((60, 520), f"{i} {v['kind']} {v['side']} mover: {v['mover']}", fill=(255, 255, 255))
    strip = np.concatenate([np.asarray(Image.fromarray(s[k]).resize((240, 136))) for k in (11, 40, 70, 95)], 1)
    Image.fromarray(np.concatenate([np.asarray(im), np.asarray(Image.fromarray(strip).resize((960, 136)))], 0)).save(
        out / f"{i}.jpg", quality=85)
    print(i, flush=True)
