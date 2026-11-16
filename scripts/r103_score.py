import csv
import json
from pathlib import Path

R = Path("/path/to/project")
P = R / "runs/r70/eval_root/predictions"
s70 = json.load(open(R / "runs/r70/score.json")) if (R / "runs/r70/score.json").exists() else {}
o7 = set()
for f in (R / "runs/r70").glob("*.json"):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if isinstance(d, dict) and "o7" in d:
        o7 = set(d["o7"])
man = json.load(open(R / "data/benchmarks/PCVE-RigidBench-full/benchmark_manifest.json"))["edits"]
off = {f"{e['scene']}/{e['case_id']}" for e in man if e["edit_kind"] == "ADD"}


def load(arm):
    f = P / arm / "metrics.csv"
    if not f.exists():
        return {}
    out = {}
    for r in csv.DictReader(open(f)):
        try:
            out[f"{r['scene']}/{r.get('case_id') or r.get('case')}"] = float(r["pes"])
        except (ValueError, TypeError, KeyError):
            pass
    return out


for arm in ("trk_d4g_s0", "trk_d4g_s1", "trk_d4g_s2", "H3D4G_s42", "H3D4G_s2", "H3D4G_s3"):
    d = load(arm)
    o = [v for k, v in d.items() if k in off]
    print(f"{arm:12s} n={len(d)} all={sum(d.values()) / max(len(d), 1):.3f}  official-ADD n={len(o)} mean={sum(o) / max(len(o), 1):.3f}")
