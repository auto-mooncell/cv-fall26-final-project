"""Round 58 unblinding: runs/r58/labels58.txt (blind sheet row labels, written before the key was opened) + blind58/key.json
-> per-arm lenient (c+s) / strict (c) totals overall and by subset, and the same excluding items flagged ITEM FLAW
(target object outside the window). Writes runs/r58/labels58_unblind.json."""
import json
from pathlib import Path

R = Path("/path/to/project/runs/r58")
its = json.load(open(R / "items.json"))
vids = sorted(its)
key = json.load(open(R / "blind58/key.json"))
lab, flaw = {}, set()
for ln in open(R / "labels58.txt"):
    if ln.startswith("#") or not ln.strip():
        continue
    n, row, l = ln.split()[:3]
    vid = vids[int(n)]
    arm = key[vid][int(row) - 1]
    lab[(vid, "ours" if arm in ("M", "A") else "K")] = l
    if "ITEM FLAW" in ln:
        flaw.add(vid)
out = {"labels": {f"{v}|{a}": l for (v, a), l in lab.items()}, "flawed": sorted(flaw), "totals": {}}
for name, keep in (("all", lambda v: True), ("valid", lambda v: v not in flaw)):
    for arm in ("ours", "K"):
        row = {}
        for sub in ("all", "touched", "camera", "addcam"):
            vs = [v for v in vids if keep(v) and (sub == "all" or its[v]["sub"] == sub)]
            ls = [lab[(v, arm)] for v in vs]
            row[sub] = {"n": len(vs), "lenient": sum(l in "cs" for l in ls), "strict": ls.count("c")}
        out["totals"][f"{name}|{arm}"] = row
        print(name, arm, {s: f"{r['lenient']}/{r['strict']} of {r['n']}" for s, r in row.items()})
json.dump(out, open(R / "labels58_unblind.json", "w"), indent=1)
