"""Round 59 unblind: runs/r59/labels59.txt (written blind) + runs/r59/blind/key.json -> runs/r59/labels59_unblind.json.
Counts lenient (c+s) and strict (c) of 81 per model (L50 = 50-step base, L8 = 8-step distilled), per round."""
import collections
import json
from pathlib import Path

O = Path("/path/to/project/runs/r59")
key = json.load(open(O / "blind/key.json"))
print("key sample:", list(key.items())[:1])
lab = {}
for ln in open(O / "labels59.txt"):
    ln = ln.split("#")[0].split()
    if len(ln) == 3:
        lab[(ln[0], int(ln[1]))] = ln[2]
assert len(lab) == 162, len(lab)


def arm_of(sheet, k):
    r, it = sheet.split("_", 1)
    e = key[f"{r}|{it}|{k}"]  # e.g. "L8_s42" / "L_s2"
    return ("L8" if e.startswith("L8") else "L50"), e


cnt = collections.defaultdict(lambda: collections.Counter())
rows = []
for (sheet, k), l in sorted(lab.items()):
    arm, e = arm_of(sheet, k)
    rnd = sheet.split("_")[0]
    for g in ("all", rnd):
        cnt[(arm, g)][l] += 1
    rows.append({"sheet": sheet, "row": k, "label": l, "arm": arm, "src": e})
out = {}
for (arm, g), c in sorted(cnt.items()):
    n = sum(c.values())
    out[f"{arm}/{g}"] = {"n": n, "c": c["c"], "s": c["s"], "w": c["w"], "lenient": c["c"] + c["s"]}
    print(f"{arm:4s} {g:5s} n={n:2d} c={c['c']:2d} s={c['s']:2d} w={c['w']:2d} lenient={c['c'] + c['s']}")
L8, L50 = out["L8/all"]["lenient"], out["L50/all"]["lenient"]
print("rule L8 >= L50 - 3:", L8, ">=", L50 - 3, "->", "SWITCH to 8 steps" if L8 >= L50 - 3 else "KEEP 50 steps")
per_item = collections.defaultdict(lambda: {"L8": 0, "L50": 0})
for r in rows:
    per_item[r["sheet"]][r["arm"]] += r["label"] in "cs"
print({k: v for k, v in per_item.items() if v["L8"] != v["L50"]})
json.dump({"counts": out, "per_item": per_item, "rows": rows}, open(O / "labels59_unblind.json", "w"), indent=1)
