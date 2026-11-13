"""Round 71A: replay-gated selection of structure hypotheses (source-only verifier)."""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r61  # noqa: E402

H = json.load(open(R / "runs/r63/eng_h.json"))
E62 = json.load(open(R / "runs/r62/engine.json"))
lad = json.load(open(R / "runs/r61/ladder.json"))
dev = [("ball_box_rebound", "soft_push"), ("dining", "heavy_cup"), ("air_hockey", "grippy"), ("air_hockey", "soft_push"),
       ("bowling", "light_ball"), ("table_marble", "soft_push"), ("toy_car", "soft_push"), ("dining", "soft_push")]
isdev = lambda i: any(s in i.split("__")[0] and c in i for s, c in dev)  # noqa: E731

rows = {}
for i, r in H.items():
    if r.get("EH3d") is None or E62.get(i, {}).get("E3d") is None:
        continue
    cands = [("none", E62[i]["replay_err_px"], 0, E62[i]["E3d"])]
    for s, ps in enumerate(r["per_seed"]):
        if ps.get("EH3d") is None or ps.get("replay_err_px") is None:
            continue
        cands.append((f"seed{s}", ps["replay_err_px"], ps.get("n_segs", 0), ps["EH3d"]))
    best_rep = min(c[1] for c in cands)
    tied = [c for c in cands if c[1] <= best_rep + 0.5]
    pick = min(tied, key=lambda c: (c[2], c[1]))
    rows[i] = {"scene": r["scene"], "pick": pick[0], "rep": pick[1], "EH3g": pick[3], "E3d": E62[i]["E3d"],
               "EH3d": r["EH3d"], "oracle": max(c[3] for c in cands),
               "cands": [{"name": c[0], "rep": c[1], "segs": c[2], "score": c[3]} for c in cands]}

rng = np.random.default_rng(71)
res = {}
for sub, sel in (("all", lambda i: True), ("heldout", lambda i: not isdev(i)),
                 ("planar", lambda i: not lad[i].get("vertical")), ("vertical", lambda i: bool(lad[i].get("vertical")))):
    ids = [i for i in rows if sel(i)]
    m = lambda k: round(float(np.mean([rows[i][k] for i in ids])), 3)  # noqa: E731
    res[sub] = {"n": len(ids), "EH3g": m("EH3g"), "EH3d": m("EH3d"), "E3d": m("E3d"), "oracle_context": m("oracle"),
                "picked_none": sum(rows[i]["pick"] == "none" for i in ids)}
    res[f"{sub}_EH3g"] = r61.boot([rows[i]["EH3g"] for i in ids], rng)
    res[f"{sub}_EH3g-E3d"] = r61.boot([rows[i]["EH3g"] - rows[i]["E3d"] for i in ids], rng)
    res[f"{sub}_EH3g-EH3d"] = r61.boot([rows[i]["EH3g"] - rows[i]["EH3d"] for i in ids], rng)
sc = {}
for i, r in rows.items():
    sc.setdefault(r["scene"], []).append(r)
res["by_scene"] = {k: {"n": len(v), "E3d": round(float(np.mean([x["E3d"] for x in v])), 2),
                       "EH3d": round(float(np.mean([x["EH3d"] for x in v])), 2),
                       "EH3g": round(float(np.mean([x["EH3g"] for x in v])), 2),
                       "picks": sorted({x["pick"] for x in v})} for k, v in sorted(sc.items())}
out = R / "runs/r71"
out.mkdir(exist_ok=True)
json.dump(rows, open(out / "gate_rows.json", "w"), indent=1)
json.dump(res, open(out / "s71a.json", "w"), indent=1)
for k, v in res.items():
    print(k, v)
