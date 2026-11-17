"""PCVE DELETE bootstrap CI for D114 (same code and RNG seed as scripts/sig_1116.py, which reported D110); no new runs."""
import json, csv, random
from collections import defaultdict
from pathlib import Path
R = Path("/path/to/project")
rng = random.Random(2026)

def boot(xs, it=10000):
    m = []
    for _ in range(it):
        s = [xs[rng.randrange(len(xs))] for _ in xs]; m.append(sum(s) / len(s))
    m.sort(); return m[int(.025 * it)], m[int(.975 * it)]

man = {f"{e['scene']}/{e['case_id']}": e["edit_kind"] for e in json.load(open(R / "data/benchmarks/PCVE-RigidBench-full/benchmark_manifest.json"))["edits"]}
split = json.load(open(R / "runs/split_r88.json"))
def load(arm):
    f = R / f"runs/r55/eval_root/predictions/{arm}/metrics.csv"; o = {}
    if not f.exists(): return None
    for r in csv.DictReader(open(f)):
        try: o[f"{r['scene']}/{r.get('case_id') or r.get('case')}"] = float(r["pes"])
        except Exception: pass
    return o
out = ["== PCVE DELETE D114, per-case 3-seed means, bootstrap 95% CI over cases (VPE 0.633 fixed reference)"]
per = defaultdict(list)
for a in ["s2_D114_s42", "s2_D114_s2", "s2_D114_s3"]:
    for k, v in load(a).items():
        if man.get(k) == "DELETE": per[k].append(v)
m = {k: sum(v) / len(v) for k, v in per.items()}
for half in ("all", "dev", "test"):
    xs = [v for k, v in m.items() if half == "all" or (k.split("/")[0] in split["dev"]) == (half == "dev")]
    lo, hi = boot(xs)
    out.append(f"  DELETE {half:4s} n {len(xs):3d} mean {sum(xs)/len(xs):.3f} [{lo:.3f}, {hi:.3f}]")
w = load("wan_vace_14b")
if w:
    for kind in ("SET", "DELETE"):
        xs = [v for k, v in w.items() if man.get(k) == kind]
        out.append(f"  wan_vace_14b (base, from metrics.csv) {kind} n {len(xs)} mean {sum(xs)/len(xs):.3f}")
print("\n".join(out))
json.dump(out, open(R / "runs/sig_d114_1117.json", "w"), indent=0)
