"""Round 149 / 147 scoring (pre-registered 2c591ba / 1ceb1a1) from r149 labels (3 raters x 2 halves, majority)."""
import json, random, re
from collections import Counter
from math import comb
D = "LOCAL_DIR/r149_blind"
key = json.load(open(f"{D}/key.json"))
side = {l.split()[0]: l.split()[1].strip("[]").split("-")[0] for l in open(f"{D}/blind/expect.txt") if l.strip()}
lab = {}
for r in (1, 2, 3):
    for h in "ab":
        for l in open(f"{D}/labels/labels_r{r}_{h}.txt", encoding="utf8"):
            m = re.match(r"^\s*([A-Z]+\d+(?:rm|null))\s+([A-Z])\b\s+([csw])\b", l)
            if m:
                lab.setdefault(r, {})[(m[1], m[2])] = m[3]
need = [(it, L) for it in key for L in key[it]]
print("rows", len(need), "missing", {r: [k for k in need if k not in lab[r]][:5] for r in lab})


def maj(it, L):
    c = Counter(lab[r][(it, L)] for r in lab).most_common()
    return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else "s"


def lb(get):
    out = {}
    for it in key:
        for L, x in key[it].items():
            for a in x["arms"]:
                out.setdefault(it, {})[a] = get(it, L)
    return out


ok = lambda g: g in ("c", "s")  # noqa: E731
ARMS = ["Z_s42", "Z_s2", "Z_s3", "ZR", "S_s42", "S_s2", "S_s3", "KC", "VC", "N"]
res = {}
for name, get in [("majority", maj)] + [(f"rater{r}", lambda it, L, r=r: lab[r][(it, L)]) for r in lab]:
    L_ = lb(get)
    row = {}
    for a in ARMS:
        ids = [i for i in L_ if a in L_[i]]
        row[a] = {"n": len(ids), "lenient": sum(ok(L_[i][a]) for i in ids), "strict": sum(L_[i][a] == "c" for i in ids),
                  "hits": sum(ok(L_[i][a]) for i in ids if side[i] == "hit")}
    res[name] = row
    print(name, " | ".join(f"{a} {v['lenient']}/{v['strict']} h{v['hits']} (n{v['n']})" for a, v in row.items()))
M = lb(maj)
rk = {"c": 2, "s": 1, "w": 0}


def sign(b, w):
    return round(min(1.0, 2 * sum(comb(b + w, i) for i in range(max(b, w), b + w + 1)) / 2 ** (b + w)), 5) if b + w else 1.0


for X in ("ZR", "KC", "VC", "S_s42"):
    ids = [i for i in M if X in M[i]]
    b = sum(rk[M[i]["Z_s42"]] > rk[M[i][X]] for i in ids); w = sum(rk[M[i]["Z_s42"]] < rk[M[i][X]] for i in ids)
    print("paired Z_s42 vs", X, b, w, sign(b, w))
# R2: Z vs S over 3 seeds on edits with S, hits only, sign-flip on per-edit count of correct seeds
ids = [i for i in M if "S_s42" in M[i] and side[i] == "hit"]
dz = {i: sum(ok(M[i][f"Z_s{k}"]) for k in (42, 2, 3)) for i in ids}
ds = {i: sum(ok(M[i][f"S_s{k}"]) for k in (42, 2, 3)) for i in ids}
diff = [dz[i] - ds[i] for i in ids]
obs = sum(diff)
rng = random.Random(0)
cnt = sum(abs(sum(d if rng.random() < .5 else -d for d in diff)) >= abs(obs) for _ in range(100000))
per_seed = {k: (sum(ok(M[i][f"Z_s{k}"]) for i in ids), sum(ok(M[i][f"S_s{k}"]) for i in ids)) for k in (42, 2, 3)}
print("R2 hits with S:", len(ids), "per seed Z vs S", per_seed, "pooled", sum(dz.values()), "vs", sum(ds.values()), "sign-flip p", cnt / 100000)
json.dump({"counts": res, "R2": {"n_hits": len(ids), "per_seed": per_seed, "Z": sum(dz.values()), "S": sum(ds.values()), "p": cnt / 100000}},
          open(f"{D}/score149.json", "w"), indent=1)
