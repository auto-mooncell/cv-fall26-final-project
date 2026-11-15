"""Round 88 (pre-registered): predictor configurations on the dev / test scene split (runs/split_r88.json), track-PES of
every DELETE (round-77 target) and SET (round-85 resolver) edit. Configs by env flags of src/track_physics2d.py.
Usage: r88_track.py NAME FLAG=V [FLAG=V ...] -> runs/r88/track_<NAME>.json + a dev / test summary line."""
import importlib, json, os, sys
import numpy as np
R = "/path/to/project"
sys.path.insert(0, R + "/scripts"); sys.path.insert(0, R + "/src")
name = sys.argv[1]
for kv in sys.argv[2:]:
    k, v = kv.split("="); os.environ[k] = v
import r60, r85, tracks as TR
import track_physics2d as PH
split = json.load(open(R + "/runs/split_r88.json"))
orc = json.load(open(R + "/runs/r77/oracle.json"))
res = {}
for i, e in r60.manifest().items():
    if e["edit_kind"] == "DELETE":
        if not orc.get(i, {}).get("oracle"):
            continue
        e2 = dict(e); e2["object_id"] = orc[i]["oracle"]; case, why = r60.load(e2)
    elif e["edit_kind"] == "SET":
        case, why = r85.load85(e)
    else:
        continue
    if case is None or not case.get("gt"):
        continue
    pred = PH.predict(case["inputs"], case["t_e"], case["T"])
    noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
    tp, t0 = TR.track_error(pred, case), TR.track_error(noedit, case)
    if t0 == t0 and tp == tp:
        res[i] = {"kind": e["edit_kind"], "half": "dev" if e["scene"] in split["dev"] else "test",
                  "tpes": max(-1.0, 1 - tp / max(t0, 1e-9))}
os.makedirs(R + "/runs/r88", exist_ok=True)
json.dump(res, open(R + f"/runs/r88/track_{name}.json", "w"), indent=1)
out = []
for h in ("dev", "test"):
    for k in ("DELETE", "SET", "all"):
        v = [r["tpes"] for r in res.values() if r["half"] == h and (k == "all" or r["kind"] == k)]
        out.append(f"{h}-{k} {np.mean(v):.3f} (n{len(v)})")
print(name, "|", " | ".join(out), flush=True)
