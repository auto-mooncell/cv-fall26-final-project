"""Round 47 figure: per item, crop around the added object, rows ORIGINAL / S / PF4 (seed 42)."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project")
O = R / "runs/r47"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402
import r46_run as R46  # noqa: E402
import r47_run as R47  # noqa: E402
SHOW = {"M1on": (11, 40, 52, 64, 76, 95), "BDon": (11, 19, 25, 31, 43, 95), "RFon": (11, 18, 24, 30, 42, 95),
        "M2": (11, 44, 56, 68, 80, 95)}
SEED = {"M1on": 42, "BDon": 2, "RFon": 3, "M2": 3}
ITS = R47.items()
blocks = []
for it, ks in SHOW.items():
    v = ITS[it]
    m = R46.added_mask(v["dir"])
    ys, xs = np.nonzero(m)
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    x0, y0 = int(np.clip(cx - 150, 0, 660)), int(np.clip(cy - 100, 0, 344))
    def row(fv, lab):
        im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(fv[min(k, len(fv) - 1)]).resize((960, 544)))[y0:y0 + 200, x0:x0 + 300] for k in ks], 1))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 8 * len(lab) + 8, 15], fill=(0, 0, 0))
        d.text((3, 2), lab, fill=(255, 255, 0))
        return np.asarray(im)
    s = SEED[it]
    blocks += [row(R37.read(v["src"]), f"{it}: original video (no block)"),
               row(np.load(O / "h3_S" / f"{it}__f3_s{s}.npz")["gen"], "S: scene text only"),
               row(np.load(O / "h3_PF4" / f"{it}__f3_s{s}.npz")["gen"], "PF4: + measured contact"),
               np.full((8, 300 * len(ks), 3), 255, np.uint8)]
Image.fromarray(np.concatenate(blocks, 0)).save(O / "show.jpg", quality=85)
print("show done")
