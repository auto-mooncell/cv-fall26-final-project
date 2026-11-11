import json
from collections import defaultdict
from pathlib import Path
O = Path("/path/to/project/runs/r53")
key = json.load(open(O / "blind/key.json"))
lab = {}
for ln in open(O / "labels53.txt"):
    ln = ln.split("#")[0].split()
    if len(ln) == 3:
        lab[f"{ln[0]}|{ln[1]}"] = ln[2]
assert len(lab) == 150 and set(lab) == set(key), (len(lab), set(key) - set(lab))
arm = lambda k: k.split("_s")[0] if "_s" in k else k.split("|")[0]
T = defaultdict(lambda: defaultdict(int))
P = defaultdict(dict)
for k, l in lab.items():
    it = k.split("|")[0]
    a = arm(key[k])
    T[a][l] += 1
    T[a]["hit" if it.endswith("rm") else "null"] += l in "cs"
    P[a][it] = P[a].get(it, "") + l
out = {}
print(f"{'arm':11s} c  s  w  len hit/9 null/6  per item (Q35rm Q35null Q56rm Q56null P141rm)")
for a in ["L", "KR", "EF", "KE", "void", "minimax", "kiwi", "vace", "lucy", "streamedit"]:
    t = T[a]
    per = " ".join("".join(sorted(P[a].get(i, ""))) for i in ["Q35rm", "Q35null", "Q56rm", "Q56null", "P141rm"])
    print(f"{a:11s}{t['c']:2d} {t['s']:2d} {t['w']:2d}  {t['c']+t['s']:2d}   {t['hit']}     {t['null']}     {per}")
    out[a] = dict(t, per=P[a])
json.dump({"by_arm": out, "rows": {k: [key[k], lab[k]] for k in key}}, open(O / "labels53_unblind.json", "w"), indent=1)
