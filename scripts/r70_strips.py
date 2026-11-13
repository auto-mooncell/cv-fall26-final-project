"""Round 70 inspection strips: one sheet per case, rows = GT edited, source, then the arms (first seed), 8 frames each
(0, 12, 24, 36, 48, 60, 72, 95) at 256x144, the row's case PES written on it (from runs/r70/s70.json per_case where it
exists, else the arm's metrics.csv). -> runs/r70/strips/<scene>__<case>.jpg and a contact sheet of the first frame
differences. Usage: r70_strips.py [ARM ...] (default C trk_phys trk_d4g_s0 B_s42 MT_s42 M_s42). Run with cosmos25 + cv."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
ER = R / "runs/r70/eval_root"
O = R / "runs/r70/strips"
FR = (0, 12, 24, 36, 48, 60, 72, 95)


def frames(p):
    import av
    out = {}
    with av.open(str(p)) as c:
        for k, f in enumerate(c.decode(video=0)):
            if k in FR:
                out[k] = np.asarray(f.to_image().resize((256, 144), Image.BILINEAR))
    last = out[max(out)] if out else np.zeros((144, 256, 3), np.uint8)
    return [out.get(k, last) for k in FR]


def pes_of(b):
    f = ER / "predictions" / b / "metrics.csv"
    return {r["global_id"]: r.get("pes") for r in csv.DictReader(open(f))} if f.exists() else {}


def main():
    arms = sys.argv[1:] or ["C", "trk_phys", "trk_d4g_s0", "B_s42", "MT_s42", "M_s42"]
    O.mkdir(parents=True, exist_ok=True)
    P = {a: pes_of(a) for a in arms}
    for e in json.load(open(ER / "benchmark_manifest.json"))["edits"]:
        gid = e["global_id"]
        rows = [("GT edited", ER / e["edited_video"], ""), ("source", ER / e["source_video"], "")]
        rows += [(a, ER / "predictions" / a / "videos" / e["scene"] / f"{e['case_id']}.mp4", P[a].get(gid, "")) for a in arms]
        tiles = []
        for name, p, s in rows:
            fr = frames(p) if p.exists() else [np.zeros((144, 256, 3), np.uint8)] * len(FR)
            t = Image.fromarray(np.concatenate(fr, 1))
            ImageDraw.Draw(t).text((4, 4), f"{name}  PES {s}", fill=(255, 255, 0))
            tiles.append(np.asarray(t))
        sheet = Image.fromarray(np.concatenate(tiles, 0))
        ImageDraw.Draw(sheet).text((4, 130), f"{gid} [{e.get('r70_group')}]: {e['prompts']['quantitative']['en'][:150]}",
                                   fill=(0, 255, 255))
        sheet.save(O / f"{e['scene']}__{e['case_id']}.jpg", quality=80)
    print("strips", len(list(O.glob("*.jpg"))))


if __name__ == "__main__":
    main()
