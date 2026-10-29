"""Round 22 v2 re-scoring analysis: per-arm means of v2 (rel_mover), v1 (rel_zone), obj_change, pres on the visible subset,
paired differences vs base_insert with bootstrap CIs, per-scenario means, seed agreement."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
arms = {p.stem: {r["pair"]: r for r in json.load(open(p))} for p in sorted(D.glob("*.json"))}
ref = arms["physics"]
vis = sorted(p for p, r in ref.items() if not r["miss"] and r.get("D_none") is not None and r["D_none"] >= 5 and r.get("rel_mover") is not None)
print(f"{D.name}: {len(ref)} pairs, visible {len(vis)}")


def scen(p):
    return "_".join(p.split("_")[1:-1]) if p.startswith("pair_p101") is False else p.split("_")[2]


def means(arm, pairs):
    rs = [arms[arm][p] for p in pairs if p in arms[arm] and not arms[arm][p]["miss"] and arms[arm][p].get("rel_mover") is not None]
    if not rs:
        return None
    return dict(n=len(rs), v2=np.mean([r["rel_mover"] for r in rs]), v1=np.mean([r["rel_zone"] for r in rs]),
                oc=np.mean([r["obj_change"] for r in rs]), pres=np.mean([r["pres"] for r in rs]), seam=np.mean([r.get("seam", np.nan) for r in rs]))


print(f"{'arm':18s} {'n':>4s} {'v2':>7s} {'v1':>7s} {'objchg':>7s} {'pres':>6s}")
for a in arms:
    m = means(a, vis)
    if m:
        print(f"{a:18s} {m['n']:4d} {m['v2']:+7.3f} {m['v1']:+7.3f} {m['oc']:7.2f} {m['pres']:6.1f}")

base = "base_insert"
print("\npaired v2 difference vs base_insert on common visible pairs (bootstrap 95% CI):")
rng = np.random.default_rng(0)
for a in arms:
    if a in (base, "none", "physics"):
        continue
    com = [p for p in vis if p in arms[a] and p in arms[base] and not arms[a][p]["miss"] and not arms[base][p]["miss"]
           and arms[a][p].get("rel_mover") is not None and arms[base][p].get("rel_mover") is not None]
    if len(com) < 10:
        continue
    d = np.array([arms[a][p]["rel_mover"] - arms[base][p]["rel_mover"] for p in com])
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    print(f"  {a:18s} n={len(com):3d} d={d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")

print("\nper-scenario v2 (visible pairs):")
groups = defaultdict(list)
for p in vis:
    groups[scen(p)].append(p)
hdr = "  " + " ".join(f"{a[:10]:>10s}" for a in arms)
print(f"{'scenario':24s} {'n':>3s}" + hdr)
for g, ps in sorted(groups.items()):
    line = f"{g:24s} {len(ps):3d}  "
    for a in arms:
        m = means(a, ps)
        line += f"{m['v2']:+10.3f} " if m else f"{'-':>10s} "
    print(line)

for a, b in [("e0", "e0_s43"), ("base_insert", "base_insert_s44"), ("e0", "e0_s44"), ("e5", "e5_s43")]:
    if a in arms and b in arms:
        com = [p for p in vis if p in arms[a] and p in arms[b] and arms[a][p].get("rel_mover") is not None and arms[b][p].get("rel_mover") is not None]
        x = np.array([arms[a][p]["rel_mover"] for p in com]); y = np.array([arms[b][p]["rel_mover"] for p in com])
        print(f"\nseed agreement {a} vs {b}: n={len(com)} means {x.mean():+.3f} / {y.mean():+.3f}, per-pair corr {np.corrcoef(x, y)[0, 1]:.2f}, mean |diff| {np.abs(x - y).mean():.3f}")
