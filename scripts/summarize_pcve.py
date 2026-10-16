"""Summarize official PCVE harness metrics.json for each scored baseline, split by edit kind."""
import json
import sys
from pathlib import Path

root = Path("/path/to/project/runs/pcve_eval_root/predictions")
for bdir in sorted(p for p in root.iterdir() if p.is_dir()):
    mfile = bdir / "metrics.json"
    if not mfile.exists():
        print(bdir.name, "no metrics.json")
        continue
    m = json.loads(mfile.read_text())
    cases = m.get("per_case") or m.get("cases") or m.get("results") or []
    print(f"== {bdir.name}: top-level keys {list(m)[:8]}, {len(cases)} cases")
    if isinstance(cases, dict):
        cases = list(cases.values())
    rows = []
    for c in cases:
        phys = c.get("physics") or c
        pes = phys.get("pes", phys.get("PES"))
        te = phys.get("te", phys.get("trajectory_error", phys.get("TE")))
        rows.append((c.get("edit_kind"), c.get("case_id"), pes, te, c.get("error") or phys.get("error")))
    for r in rows:
        print("  ", r)
    agg = m.get("aggregate") or m.get("summary")
    if agg:
        print("  aggregate:", json.dumps(agg)[:800])
