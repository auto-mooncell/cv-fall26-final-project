"""Summary of runs/r20_heldout/*.json: mean track rel per arm (primary: D_none >= 5 px), all non-miss, cov06 >= 0.95 subset;
plus a paired difference against E0 with a bootstrap 95 % interval."""
import json
import sys
from pathlib import Path

import numpy as np

d = Path("/path/to/project/runs/r20_heldout")
arms = {p.stem: {r["pair"]: r for r in json.loads(p.read_text())} for p in sorted(d.glob("*.json"))}
ref = arms.get("r20_e0", {})
rng = np.random.default_rng(0)
print(f"{'arm':14s} {'n':>4s} {'vis':>7s} {'all':>7s} {'cov95':>7s} {'D':>6s}  vs E0 (vis, paired, 95% CI)")
for name, rows in arms.items():
    ok = [r for r in rows.values() if not r["miss"]]
    vis = [r for r in ok if r["D_none"] >= 5]
    cov = [r for r in vis if r["cov06"] >= 0.95]
    m = lambda xs: np.mean([r["rel"] for r in xs]) if xs else float("nan")
    diff = [r["rel"] - ref[r["pair"]]["rel"] for r in vis if r["pair"] in ref and not ref[r["pair"]]["miss"]]
    ci = ""
    if diff and name != "r20_e0":
        b = [np.mean(rng.choice(diff, len(diff))) for _ in range(2000)]
        ci = f"{np.mean(diff):+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
    print(f"{name:14s} {len(vis):4d} {m(vis):+7.3f} {m(ok):+7.3f} {m(cov):+7.3f} {np.mean([r['D'] for r in vis]) if vis else 0:6.1f}  {ci}")
