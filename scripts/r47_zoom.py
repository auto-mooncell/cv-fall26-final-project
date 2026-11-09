"""Round 47 zoom sheets for blind labelling: crop around the added object (box +-150 x, +-100 y), 10 frames
(11, then 8 frames from the original-video overlap/contact frame k0 - 6 in steps of 6, then 95), rows = ORIGINAL,
INPUT, clips A-I in the blind order of runs/r47/blind_key.json (letters only are drawn). -> runs/r47/blind/zoom_<it>.jpg"""
import json
import os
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


def main():
    key = json.load(open(O / "blind_key.json"))
    ct = json.load(open(O / "contact.json"))
    for it, v in R47.items().items():
        if os.environ.get("ONLY") and it != os.environ["ONLY"]:
            continue
        m = R46.added_mask(v["dir"])
        ys, xs = np.nonzero(m)
        cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
        x0, y0 = int(np.clip(cx - 150, 0, 960 - 300)), int(np.clip(cy - 100, 0, 544 - 200))
        c = ct[it]
        k0 = int(os.environ["K0"]) if it == os.environ.get("ONLY") else c["k"] if c["k"] is not None else (c["frames"][0][0] if c["frames"] else 20)
        ks = [11] + [int(np.clip(k0 - 6 + 6 * j, 12, 94)) for j in range(8)] + [95]
        def row(fv, lab):
            im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(fv[min(k, len(fv) - 1)]).resize((960, 544)))[y0:y0 + 200, x0:x0 + 300] for k in ks], 1))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
            d.text((3, 2), lab, fill=(255, 255, 0))
            return np.asarray(im)
        rows = [row(R37.read(v["src"]), f"{it} ORIGINAL"), row(R37.read(v["dir"] / "none.mp4"), "INPUT")]
        for L in sorted(key[it]):
            a, s = key[it][L].split("_s")
            rows.append(row(np.load(O / f"h3_{a}" / f"{it}__f3_s{s}.npz")["gen"], L))
        hdr = Image.new("RGB", (rows[0].shape[1], 16), (20, 20, 20))
        ImageDraw.Draw(hdr).text((4, 2), "frames " + " ".join(map(str, ks)), fill=(0, 255, 255))
        Image.fromarray(np.concatenate([np.asarray(hdr)] + rows, 0)).save(O / "blind" / f"zoom_{it}{os.environ.get("SUF", "")}.jpg", quality=85)
        print("zoom", it, ks, flush=True)


if __name__ == "__main__":
    main()
