"""Round 48 figure: one item per type plus the soft gap. Crop around the added object, rows ORIGINAL / S /
PF4 / O. Seed = first of 42, 2, 3 where my blind label has S wrong and PF4 right (illustrative pick, stated)."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project")
O = R / "runs/r48"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402
import r48_run as R48  # noqa: E402
key, lab = json.load(open(O / "blind_key.json")), json.load(open(O / "labels_clips.json"))
ct = json.load(open(O / "contact.json"))
SHOW = ["BNball", "I1bottle", "RRpillow"]


def label(it, arm, s):
    inv = {v: k for k, v in key[it].items()}
    return lab[it][ord(inv[f"{arm}_s{s}"]) - 65]


blocks = []
for it in SHOW:
    v = R48.ITEMS[it]
    seed = next((s for s in (42, 2, 3) if label(it, "S", s) != "c" and label(it, "PF4", s) == "c"), 42)
    m = R48.added_mask(O / "edit" / it)
    ys, xs = np.nonzero(m)
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    x0, y0 = int(np.clip(cx - 150, 0, 660)), int(np.clip(cy - 100, 0, 344))
    k0 = ct[it]["k"]
    ks = [11] + [int(np.clip(k0 - 6 + 8 * j, 12, 94)) for j in range(5)] + [95]

    def row(fv, lab_):
        im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(fv[min(k, len(fv) - 1)]).resize((960, 544)))
                                             [y0:y0 + 200, x0:x0 + 300] for k in ks], 1))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 7 * len(lab_) + 8, 15], fill=(0, 0, 0))
        d.text((3, 2), lab_, fill=(255, 255, 0))
        return np.asarray(im)

    g = lambda a: np.load(O / f"h3_{a}" / f"{it}__f3_s{seed}.npz")["gen"]  # noqa: E731
    blocks += [row(R37.read(R / v["src_mp4"]), f"{it}: original video (nothing added)"),
               row(g("S"), f"S: scene text only (seed {seed})"),
               row(g("PF4"), "PF4: + measured contact -> VLM outcome"),
               row(g("O"), "O: my hand-written outcome"),
               np.full((8, 300 * len(ks), 3), 255, np.uint8)]
    print(it, "seed", seed, ks)
Image.fromarray(np.concatenate(blocks, 0)).save(O / "show.jpg", quality=85)
print("show done")
