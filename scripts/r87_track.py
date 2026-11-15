"""Round 87 check (CPU): track-PES of every PCVE delete (round-77 target) and SET edit (round-85 resolver), predictor
with and without the impulse-direction check (PHYS_DIRCHECK). Prints per kind and per changed case."""
import importlib, json, os, sys
import numpy as np
R = "/path/to/project"
sys.path.insert(0, R + "/scripts"); sys.path.insert(0, R + "/src")
import r60, r85, tracks as TR
orc = json.load(open(R + "/runs/r77/oracle.json"))
res = {}
for flag in ("0", "1"):
    os.environ["PHYS_DIRCHECK"] = flag
    import track_physics2d as PH
    importlib.reload(PH)
    for i, e in r60.manifest().items():
        if e["edit_kind"] == "DELETE":
            if not orc.get(i, {}).get("oracle"):
                continue
            e2 = dict(e); e2["object_id"] = orc[i]["oracle"]
            case, why = r60.load(e2)
        elif e["edit_kind"] == "SET":
            case, why = r85.load85(e)
        else:
            continue
        if case is None or not case.get("gt"):
            continue
        pred = PH.predict(case["inputs"], case["t_e"], case["T"])
        noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
        tp, t0 = TR.track_error(pred, case), TR.track_error(noedit, case)
        tpes = max(-1.0, 1 - tp / max(t0, 1e-9)) if t0 == t0 and tp == tp else None
        res.setdefault(i, {"kind": e["edit_kind"]})[flag] = tpes
for k in ("DELETE", "SET"):
    a = [v["0"] for v in res.values() if v["kind"] == k and v.get("0") is not None and v.get("1") is not None]
    b = [v["1"] for v in res.values() if v["kind"] == k and v.get("0") is not None and v.get("1") is not None]
    print(k, "n", len(a), "track-PES off", round(float(np.mean(a)), 3), "on", round(float(np.mean(b)), 3))
for i, v in sorted(res.items(), key=lambda x: -(abs((x[1].get("1") or 0) - (x[1].get("0") or 0)))):
    if v.get("0") is not None and v.get("1") is not None and abs(v["1"] - v["0"]) > 0.05:
        print("%+.2f %-62s off %.2f on %.2f" % (v["1"] - v["0"], i, v["0"], v["1"]))
json.dump(res, open(R + "/runs/r87_track.json", "w"), indent=1)
