"""delete / SET PES per arm from predictions/s2_<ARM>/metrics.csv: python3 pes_arm.py ARM1 ARM2 ... (seeds _s42/_s2/_s3 averaged)"""
import csv, json, sys
from pathlib import Path
R = Path("/path/to/project")
man = {f"{e['scene']}/{e['case_id']}": e["edit_kind"] for e in json.load(open(R / "data/benchmarks/PCVE-RigidBench-full/benchmark_manifest.json"))["edits"]}
split = json.load(open(R / "runs/split_r88.json"))
def load(arm):
    f = R / f"runs/r55/eval_root/predictions/s2_{arm}/metrics.csv"
    if not f.exists():
        return None
    out = {}
    for r in csv.DictReader(open(f)):
        k = f"{r.get('scene')}/{r.get('case_id') or r.get('case')}"
        try:
            out[k] = float(r["pes"])
        except (KeyError, ValueError, TypeError):
            pass
    return out
kind = "DELETE"
if sys.argv[1] in ("DELETE", "SET"):
    kind = sys.argv.pop(1)
per = {}
for arm in sys.argv[1:]:
    seeds = [s for s in ("_s42", "_s2", "_s3") if load(arm + s)] or [""]
    ms, halves, cases = [], {"dev": [], "test": []}, {}
    for s in seeds:
        d = load(arm + s) or {}
        ks = [k for k in d if man.get(k) == kind]
        ms.append(sum(d[k] for k in ks) / max(len(ks), 1))
        for k in ks:
            cases.setdefault(k, []).append(d[k])
    for k, v in cases.items():
        halves["dev" if k.split("/")[0] in split["dev"] else "test"].append(sum(v) / len(v))
    print(arm, kind, "n", len(cases), [round(x, 3) for x in ms], "mean", round(sum(ms) / len(ms), 3),
          {h: round(sum(v) / max(len(v), 1), 3) for h, v in halves.items()}, flush=True)
    per[arm] = {k: sum(v) / len(v) for k, v in cases.items()}
if len(per) == 2:
    a, b = list(per)
    for k in sorted(per[a]):
        if k in per[b] and abs(per[a][k] - per[b][k]) > 0.1:
            print(f"  {per[a][k]:+.2f} {per[b][k]:+.2f} {k}")
