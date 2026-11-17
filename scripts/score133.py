"""Round 133 scoring: per-row labels from 3 rater slots (each = halves a + b), majority per row (ties -> s),
lenient (c+s) and strict (c) per arm, rule CF >= X + 9 of 64 lenient for X in K, VACE, under the majority and each rater."""
import json, re, sys
from collections import Counter
from pathlib import Path
D = Path(__file__).parent
key = json.load(open(sys.argv[1]))           # key.json (vid -> order of rows 1..4)
vids = sorted(key)
lab = {}
for r in (1, 2, 3):
    lab[r] = {}
    for h in "ab":
        for l in open(D / "labels" / f"labels_r{r}_{h}.txt", encoding="utf8"):
            m = re.match(r"^\s*(\d\d)\s+([1-4])\s+([csw])\b", l)
            if m:
                lab[r][(int(m[1]), int(m[2]))] = m[3]
for r in lab:
    miss = [(n, k) for n in range(64) for k in range(1, 5) if (n, k) not in lab[r]]
    print(f"rater {r}: {len(lab[r])} labels, missing {miss[:10]}")


def arm_counts(get):
    out = {}
    for n, v in enumerate(vids):
        for k, a in enumerate(key[v], 1):
            x = get(n, k)
            if x is None:
                continue
            c = out.setdefault(a, Counter())
            c[x] += 1
    return out


def maj(n, k):
    xs = [lab[r].get((n, k)) for r in lab]
    xs = [x for x in xs if x]
    if not xs:
        return None
    m = Counter(xs).most_common()
    return m[0][0] if len(m) == 1 or m[0][1] > m[1][1] else "s"


res = {"majority": arm_counts(maj)}
for r in lab:
    res[f"rater{r}"] = arm_counts(lambda n, k, r=r: lab[r].get((n, k)))
for name, cnt in res.items():
    row = {a: (c["c"] + c["s"], c["c"]) for a, c in cnt.items()}
    rule = {X: row["CF"][0] >= row[X][0] + 9 for X in ("K", "VACE")}
    print(name, " ".join(f"{a}: len {l} str {s}" for a, (l, s) in sorted(row.items())), "| rule", rule)
# paired, majority: per video CF vs VACE
from math import comb
pr = {"CF>V": [], "V>CF": []}
for n, v in enumerate(vids):
    lab_ = {a: maj(n, k) for k, a in enumerate(key[v], 1)}
    rank = {"c": 2, "s": 1, "w": 0}
    if rank[lab_["CF"]] > rank[lab_["VACE"]]: pr["CF>V"].append((n, lab_["CF"], lab_["VACE"]))
    if rank[lab_["CF"]] < rank[lab_["VACE"]]: pr["V>CF"].append((n, lab_["CF"], lab_["VACE"]))
a, b = len(pr["CF>V"]), len(pr["V>CF"])
p = sum(comb(a + b, i) for i in range(max(a, b), a + b + 1)) / 2 ** (a + b) * 2
print("paired CF>VACE", a, pr["CF>V"], "VACE>CF", b, pr["V>CF"], "two-sided sign p", round(min(p, 1), 4))
