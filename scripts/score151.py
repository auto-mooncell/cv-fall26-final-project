import json, re
from collections import Counter
from math import comb
D = "LOCAL_DIR/r151_blind"
key = json.load(open(f"{D}/key.json"))
lab = {}
for r in (1, 2, 3):
    for h in "ab":
        for l in open(f"{D}/labels/labels_r{r}_{h}.txt", encoding="utf8"):
            m = re.match(r"^\s*(r\d+b?_[A-Za-z0-9]+)\s+([A-Z])\b\s+([csw])\b", l)
            if m:
                lab.setdefault(r, {})[(m[1], m[2])] = m[3]
need = [(i, L) for i in key for L in key[i]]
print("rows", len(need), "missing", {r: [k for k in need if k not in lab[r]][:5] for r in lab})


def maj(i, L):
    c = Counter(lab[r][(i, L)] for r in lab).most_common()
    return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else "s"


ok = lambda g: g in ("c", "s")  # noqa: E731
res = {}
for name, get in [("majority", maj)] + [(f"rater{r}", lambda i, L, r=r: lab[r].get((i, L), "w")) for r in lab]:
    cnt = {}
    for i in key:
        kind = "rm" if i.endswith("rm") or "null" in i else "ins"
        for L, a in key[i].items():
            m = a.rsplit("_s", 1)[0]
            c = cnt.setdefault(m, {"n": 0, "lenient": 0, "strict": 0})
            c["n"] += 1; c["lenient"] += ok(get(i, L)); c["strict"] += get(i, L) == "c"
    res[name] = cnt
    print(name, " | ".join(f"{m} {c['lenient']}/{c['strict']} of {c['n']}" for m, c in sorted(cnt.items(), key=lambda x: -x[1]["lenient"])))
rk = {"c": 2, "s": 1, "w": 0}
for X in ("bernini", "kiwi", "vace", "lucy", "streamedit", "rose", "void", "minimax", "effecterase", "copy"):
    b = w = 0
    for i in key:
        Ls = {a.rsplit("_s", 1)[0]: L for L, a in key[i].items()}
        if X not in Ls:
            continue
        z, x = rk[maj(i, Ls["Z"])], rk[maj(i, Ls[X])]
        b += z > x; w += z < x
    p = min(1, 2 * sum(comb(b + w, k) for k in range(max(b, w), b + w + 1)) / 2 ** (b + w)) if b + w else 1
    print("paired Z vs", X, b, w, round(p, 5))
json.dump(res, open(f"{D}/score151.json", "w"), indent=1)
