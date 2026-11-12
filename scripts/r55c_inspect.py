"""Round 55c inspection: SET items ranked by PZ's PES (with P, the zone fraction, the divergence frame), and frame strips
(rows: source, GT, P, PZ; 6 frames from the divergence on; zone box in red) for the best and worst PZ SET items
-> runs/r55c/inspect/<rank>_<id>.jpg, runs/r55c/inspect/set_rank.txt. Run with cosmos25 + cv."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import r55c as Z  # noqa: E402

D = Z.O / "inspect"


def main():
    D.mkdir(exist_ok=True)
    pz, p = Z.pes("s2_PZ"), Z.pes("s2_P")
    ne = Z.pes("no_edit")
    zi = json.load(open(Z.O / "zones.json"))
    m = {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(Z.BM / "benchmark_manifest.json"))["edits"]}
    gid = {}
    for i in zi:
        e = m[i]
        for k in pz:
            if k.endswith(e["case_id"]) and e["scene"] in k:
                gid[i] = k
    rows = sorted((pz[gid[i]][0], i) for i in zi if i in gid and pz[gid[i]][1] == "SET")
    with open(D / "set_rank.txt", "w") as f:
        for v, i in rows:
            ln = (f"{v:+.3f} P {p[gid[i]][0]:+.3f} none {ne.get(gid[i], (0,))[0]:+.3f} frac {zi[i]['frac']:.3f} "
                  f"te {zi[i]['t_e_P']} {i}")
            f.write(ln + "\n")
            print(ln)
    pick = [("best", rows[-1]), ("best", rows[-2]), ("worst", rows[0]), ("worst", rows[1]), ("worst", rows[2])]
    for tag, (v, i) in pick:
        e = m[i]
        te = zi[i]["t_e_P"]
        fr = np.linspace(max(te, 1), 95, 6).astype(int)
        vids = [("src", Z.read(Z.BM / "scenes" / e["scene"] / "cases" / e["source_case_id"] / "video.mp4")),
                ("GT", Z.read(Z.BM / "scenes" / e["scene"] / "cases" / e["case_id"] / "video.mp4")),
                ("P", Z.read(Z.ER / "predictions/s2_P/videos" / e["scene"] / f"{e['case_id']}.mp4")),
                ("PZ", Z.read(Z.ER / "predictions/s2_PZ/videos" / e["scene"] / f"{e['case_id']}.mp4"))]
        tw, th = 320, 180
        img = Image.new("RGB", (tw * 6, th * 4 + 20))
        dr = ImageDraw.Draw(img)
        b = zi[i]["box"]
        for r, (lab, vv) in enumerate(vids):
            for c, t in enumerate(fr):
                img.paste(Image.fromarray(vv[t]).resize((tw, th)), (c * tw, 20 + r * th))
                if b:
                    dr.rectangle([c * tw + b[0] // 2, 20 + r * th + b[1] // 2, c * tw + b[2] // 2, 20 + r * th + b[3] // 2],
                                 outline=(255, 0, 0))
            dr.text((3, 23 + r * th), lab, fill=(255, 255, 0))
        dr.text((3, 3), f"{tag} PZ {v:+.3f} P {p[gid[i]][0]:+.3f} {i} frames {list(fr)}", fill=(255, 255, 255))
        img.save(D / f"{tag}_{i}.jpg", quality=85)
        print("strip", tag, i, flush=True)


if __name__ == "__main__":
    main()
