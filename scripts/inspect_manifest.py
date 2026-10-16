"""Print a compact view of runs/gate0_manifest.json (one line per case)."""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "runs/gate0_manifest.json"
m = json.load(open(path))
cases = m.get("cases", m) if isinstance(m, dict) else m
print("top-level keys:", list(m)[:10] if isinstance(m, dict) else type(m).__name__)
print("n cases:", len(cases))
for c in cases[:40]:
    keys = list(c)
    iv = c.get("intervention")
    itype = iv.get("type") if isinstance(iv, dict) else iv
    print(c.get("id") or c.get("case_id"), "|", c.get("source"), "|", itype, "|", keys)
if cases:
    print(json.dumps(cases[0], indent=1)[:2500])
