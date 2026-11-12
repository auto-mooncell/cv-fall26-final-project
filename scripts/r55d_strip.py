"""Round 55d frame check: rows source, GT, PZ, G85 (and G95 when present), 6 frames from the divergence on, zone box in red.
Usage: r55d_strip.py <id> [...] -> runs/r55d/inspect/<id>.jpg. Run with cosmos25 + cv."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import r55c as Z  # noqa: E402

O = Z.R / "runs/r55d"


def main():
    (O / "inspect").mkdir(exist_ok=True)
    zi = json.load(open(Z.O / "zones.json"))
    m = {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(Z.BM / "benchmark_manifest.json"))["edits"]}
    for i in sys.argv[1:]:
        e = m[i]
        te = zi[i]["t_e_P"]
        fr = np.linspace(max(te, 1), 95, 6).astype(int)
        rows = [("src", Z.read(Z.BM / "scenes" / e["scene"] / "cases" / e["source_case_id"] / "video.mp4")),
                ("GT", Z.read(Z.BM / "scenes" / e["scene"] / "cases" / e["case_id"] / "video.mp4")),
                ("PZ", Z.read(Z.ER / "predictions/s2_PZ/videos" / e["scene"] / f"{e['case_id']}.mp4"))]
        for a in ("G85", "G95"):
            p = O / f"h3_{a}" / f"{i}__f1_s42.npz"
            if p.exists():
                g = np.load(p)["gen"]
                rows.append((a, np.stack([np.asarray(Image.fromarray(f).resize((640, 360))) for f in g[:96]])))
        tw, th = 320, 180
        img = Image.new("RGB", (tw * 6, th * len(rows) + 20))
        dr = ImageDraw.Draw(img)
        b = zi[i]["box"]
        for r, (lab, vv) in enumerate(rows):
            for c, t in enumerate(fr):
                img.paste(Image.fromarray(vv[t]).resize((tw, th)), (c * tw, 20 + r * th))
                if b:
                    dr.rectangle([c * tw + b[0] // 2, 20 + r * th + b[1] // 2, c * tw + b[2] // 2, 20 + r * th + b[3] // 2],
                                 outline=(255, 0, 0))
            dr.text((3, 23 + r * th), lab, fill=(255, 255, 0))
        dr.text((3, 3), f"{i} frames {[int(x) for x in fr]}", fill=(255, 255, 255))
        img.save(O / "inspect" / f"{i}.jpg", quality=85)
        print("strip", i, flush=True)


if __name__ == "__main__":
    main()
