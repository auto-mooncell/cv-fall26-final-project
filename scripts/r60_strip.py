"""Round 60 frame check: rows source, GT, T (proxy pasted, no generator), Q85, QZ85, G85 (oracle path), 6 frames from the
predicted divergence on, predicted zone box in red. With no ids, picks items automatically: best / worst / middle QZ85 SET
items, the largest |QZ85 - T| gaps, and 3 DELETE items. -> runs/r60/inspect/<id>.jpg. Run with cosmos25 + cv."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import r55c as Z  # noqa: E402

O = Z.R / "runs/r60"
ARMS = ("T", "Q85", "QZ85", "G85")


def pes(a):
    p = Z.ER / f"predictions/s2_{a}/metrics.csv"
    return {f"{r['scene']}__{r['case_id']}": (r["edit_kind"], r["property"], float(r["pes"]) if r["pes"] else None)
            for r in csv.DictReader(open(p))}


def pick():
    q, t = pes("QZ85"), pes("T")
    s = sorted((v[2], k) for k, v in q.items() if v[0] == "SET" and v[2] is not None)
    d = sorted((v[2], k) for k, v in q.items() if v[0] == "DELETE" and v[2] is not None)
    gap = sorted(((abs(q[k][2] - t[k][2]), k) for k in q if q[k][2] is not None and t.get(k, (0, 0, None))[2] is not None),
                 reverse=True)
    ids = [k for _, k in s[-3:]] + [k for _, k in s[:3]] + [s[len(s) // 2][1]] + [k for _, k in gap[:3]] + \
          [d[-1][1], d[len(d) // 2][1], d[0][1]]
    return list(dict.fromkeys(ids))


def main():
    (O / "inspect").mkdir(exist_ok=True)
    zi = json.load(open(O / "zones.json"))
    m = {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(Z.BM / "benchmark_manifest.json"))["edits"]}
    sc = {a: pes(a) for a in ARMS}
    for i in (sys.argv[1:] or pick()):
        e = m[i]
        z = zi.get(i) or {}
        te = z.get("t_e") or z.get("t_e_P") or 1
        fr = np.linspace(max(int(te), 1), 95, 6).astype(int)
        rows = [("src", Z.read(Z.BM / "scenes" / e["scene"] / "cases" / e["source_case_id"] / "video.mp4")),
                ("GT", Z.read(Z.BM / "scenes" / e["scene"] / "cases" / e["case_id"] / "video.mp4"))]
        for a in ARMS:
            p = Z.ER / f"predictions/s2_{a}/videos" / e["scene"] / f"{e['case_id']}.mp4"
            if p.exists():
                v = sc[a].get(i, (0, 0, None))[2]
                rows.append((f"{a} pes {v if v is None else round(v, 2)}", Z.read(p)))
        tw, th = 320, 180
        img = Image.new("RGB", (tw * 6, th * len(rows) + 20))
        dr = ImageDraw.Draw(img)
        b = z.get("box")
        for r, (lab, vv) in enumerate(rows):
            for c, t in enumerate(fr):
                t = min(t, len(vv) - 1)
                img.paste(Image.fromarray(vv[t]).resize((tw, th)), (c * tw, 20 + r * th))
                if b:
                    dr.rectangle([c * tw + b[0] // 2, 20 + r * th + b[1] // 2, c * tw + b[2] // 2, 20 + r * th + b[3] // 2],
                                 outline=(255, 0, 0))
            dr.text((3, 23 + r * th), lab, fill=(255, 255, 0))
        dr.text((3, 3), f"{i} | {e.get('edit_dsl', '')[:90]} | frames {[int(x) for x in fr]}", fill=(255, 255, 255))
        img.save(O / "inspect" / f"{i}.jpg", quality=80)
        print("strip", i, {a: sc[a].get(i, (0, 0, None))[2] for a in ARMS}, flush=True)


if __name__ == "__main__":
    main()
