import json, re, sys
from collections import Counter
from math import comb
D = "LOCAL_DIR/r141_blind"
key = json.load(open(f"{D}/key.json"))
items = {l.split()[0]: l.split()[1].strip("[]").split("-")[0] for l in open(f"{D}/blind/expect.txt") if l.strip()}
lab = {}
for r in (1, 2, 3):
    for h in "ab":
        for l in open(f"{D}/labels/labels_r{r}_{h}.txt", encoding="utf8"):
            m = re.match(r"^\s*([A-Z]+\d+(?:rm|null))\s+([A-Z])\b\s+([csw])\b", l)
            if m:
                lab.setdefault(r, {})[(m[1], m[2])] = m[3]
need = [(it, L) for it in key for L in key[it]]
miss = {r: [k for k in need if k not in lab[r]] for r in lab}
print("rows", len(need), "missing", {r: v[:6] for r, v in miss.items()})
if any(miss.values()) and "--force" not in sys.argv:
    sys.exit(1)


def maj(it, L):
    c = Counter(lab[r][(it, L)] for r in lab if (it, L) in lab[r]).most_common()
    return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else "s"


ARMS = ["OURS", "MM", "ROSE", "EE", "K", "VOID", "N"]
for name, get in [("majority", maj)] + [(f"rater{r}", lambda it, L, r=r: lab[r].get((it, L), "w")) for r in lab]:
    cnt = {a: {"all": Counter(), "hit": Counter(), "null": Counter()} for a in ARMS}
    for it in key:
        for L, x in key[it].items():
            g = get(it, L)
            for a in x["arms"]:
                cnt[a]["all"][g] += 1
                cnt[a][items[it]][g] += 1
    row = {a: {s: c[s]["c"] + c[s]["s"] for s in ("all", "hit", "null")} | {"strict": c["all"]["c"]} for a, c in cnt.items()}
    print(name, " | ".join(f"{a} {row[a]['all']}/{row[a]['strict']} (h{row[a]['hit']} n{row[a]['null']})" for a in ARMS),
          "| rule", all(row["OURS"]["all"] >= row[a]["all"] + 9 for a in ARMS[1:6]))
rk = {"c": 2, "s": 1, "w": 0}
for X in ARMS[1:6]:
    b = w = 0
    for it in key:
        o = next(L for L, x in key[it].items() if "OURS" in x["arms"])
        y = next(L for L, x in key[it].items() if X in x["arms"])
        b += rk[maj(it, o)] > rk[maj(it, y)]; w += rk[maj(it, o)] < rk[maj(it, y)]
    p = min(1, 2 * sum(comb(b + w, i) for i in range(max(b, w), b + w + 1)) / 2 ** (b + w)) if b + w else 1
    print("paired OURS vs", X, "better", b, "worse", w, "p", round(p, 5))
