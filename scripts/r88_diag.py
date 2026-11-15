"""Round 88 dev audit (dev scenes only, runs/split_r88.json): per severe case, what the predictor was given and did."""
import json, sys
import numpy as np
R = "/path/to/project"
sys.path.insert(0, R + "/scripts"); sys.path.insert(0, R + "/src")
import r60, r85, tracks as TR, track_physics2d as PH
orc = json.load(open(R + "/runs/r77/oracle.json"))
man = r60.manifest()
for i in sys.argv[1:]:
    e = man[i]
    if e["edit_kind"] == "DELETE":
        e2 = dict(e); e2["object_id"] = orc[i]["oracle"]; case, why = r60.load(e2)
    else:
        case, why = r85.load85(e)
    print("=" * 100); print(i, "|", e["edit_dsl"], "| t_e", case["t_e"] if case else None, "|", why or "")
    if case is None:
        continue
    inp = case["inputs"]; ins = inp[TR.INS]
    src = {k: PH.smooth(TR.fill(v["uv"])) for k, v in inp.items() if k != TR.INS}
    radii = {k: v["r"] for k, v in inp.items() if "r" in v}
    walls = []
    ev = PH.source_events(src, radii, walls=walls)
    print("target", ins.get("target"), ins.get("prop"), ins.get("factor"), "| radii", {k: round(v) for k, v in radii.items()})
    print("events", ev, "| walls", [(p.round(0).tolist(), n.round(2).tolist()) for p, n, _ in walls])
    pred = PH.predict(inp, case["t_e"], case["T"])
    gt = case.get("gt", {})
    for k in src:
        s = TR.fill(inp[k]["uv"])
        line = [f"{k:>18s}"]
        for t in (case["t_e"], 20, 40, 60, 95):
            t = min(t, case["T"] - 1)
            g = gt[k][t] if k in gt and not np.isnan(gt[k][t, 0]) else None
            p = pred[k][t] if k in pred and not np.isnan(pred[k][t, 0]) else None
            line.append(f"t{t}: S{s[t].round(0).astype(int).tolist()} G{None if g is None else g.round(0).astype(int).tolist()} P{None if p is None else p.round(0).astype(int).tolist()}")
        print(" | ".join(line))
