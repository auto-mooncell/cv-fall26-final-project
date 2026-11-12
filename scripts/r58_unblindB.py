"""Round 58 add-subset unblinding: labels58B.txt + blind58B/key.json -> per-arm totals for K, A, B, and the test-retest
agreement of K and A with their first labels (labels58_unblind.json). Writes runs/r58/labels58B_unblind.json."""
import json
from pathlib import Path

R = Path("/path/to/project/runs/r58")
its = json.load(open(R / "items.json"))
vids = [v for v in sorted(its) if its[v]["sub"] == "addcam"]
key = json.load(open(R / "blind58B/key.json"))
first = json.load(open(R / "labels58_unblind.json"))["labels"]
lab = {}
for ln in open(R / "labels58B.txt"):
    if ln.startswith("#") or not ln.strip():
        continue
    n, row, l = ln.split()[:3]
    v = vids[int(n)]
    lab[(v, key[v][int(row) - 1])] = l
tot = {}
for a in ("K", "A", "B"):
    ls = [lab[(v, a)] for v in vids]
    tot[a] = {"lenient": sum(l in "cs" for l in ls), "strict": ls.count("c"), "labels": dict(zip(vids, ls))}
    print(a, "lenient", tot[a]["lenient"], "strict", tot[a]["strict"], "".join(ls))
agree = {a: sum(lab[(v, a)] == first[f"{v}|{'ours' if a == 'A' else 'K'}"] for v in vids) for a in ("K", "A")}
print("retest agreement (of 10)", agree)
json.dump({"totals": tot, "retest_agreement": agree}, open(R / "labels58B_unblind.json", "w"), indent=1)
