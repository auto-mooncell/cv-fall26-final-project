"""Round 55c post-hoc split (not pre-registered): does PZ succeed on SET edits that REDUCE motion and fail on ones that
need new or larger motion? Motion = mean over frames >= t_e_P of the fraction of zone pixels with |frame diff| > 12
(640x360). Ratio GT / source -> "less" (< 0.8), "more" (> 1.25), "same". Prints PZ and P PES by group and the
divergence-at-frame-0 split. -> runs/r55c/motion_split.json. Run with cosmos25 + cv."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import r55c as Z  # noqa: E402


def mot(v, box, te):
    x0, y0, x1, y1 = box
    c = v[:, y0:y1, x0:x1].astype(np.int16)
    d = (np.abs(np.diff(c, axis=0)).max(-1) > 12).mean((1, 2))
    return float(d[max(te, 0):].mean())


def main():
    pz, p, ne = Z.pes("s2_PZ"), Z.pes("s2_P"), Z.pes("no_edit")
    zi = json.load(open(Z.O / "zones.json"))
    m = {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(Z.BM / "benchmark_manifest.json"))["edits"]}
    out = {}
    for i, z in zi.items():
        e = m[i]
        k = next((k for k in pz if k.endswith(e["case_id"]) and e["scene"] in k), None)
        if k is None or pz[k][1] != "SET" or not z["box"]:
            continue
        g = Z.read(Z.BM / "scenes" / e["scene"] / "cases" / e["case_id"] / "video.mp4")
        s = Z.read(Z.BM / "scenes" / e["scene"] / "cases" / e["source_case_id"] / "video.mp4")
        mg, ms = mot(g, z["box"], z["t_e_P"]), mot(s, z["box"], z["t_e_P"])
        r = mg / max(ms, 1e-4)
        out[i] = {"pz": pz[k][0], "p": p[k][0], "none": ne.get(k, (0.0,))[0], "gt_motion": round(mg, 4),
                  "src_motion": round(ms, 4), "ratio": round(r, 3), "te0": z["t_e_P"] <= 1,
                  "group": "less" if r < 0.8 else "more" if r > 1.25 else "same"}
    res = {}
    for name, sel in [("less", lambda d: d["group"] == "less"), ("same", lambda d: d["group"] == "same"),
                      ("more", lambda d: d["group"] == "more"), ("te0", lambda d: d["te0"]),
                      ("te>1", lambda d: not d["te0"])]:
        xs = [d for d in out.values() if sel(d)]
        if not xs:
            continue
        res[name] = {"n": len(xs), "pz": round(float(np.mean([d["pz"] for d in xs])), 3),
                     "p": round(float(np.mean([d["p"] for d in xs])), 3),
                     "pz_better": sum(d["pz"] >= 0.05 for d in xs), "pz_worse": sum(d["pz"] <= -0.05 for d in xs),
                     "pz_minus_p": round(float(np.mean([d["pz"] - d["p"] for d in xs])), 3)}
        print(name, res[name], flush=True)
    json.dump({"groups": res, "items": out}, open(Z.O / "motion_split.json", "w"), indent=1)


if __name__ == "__main__":
    main()
