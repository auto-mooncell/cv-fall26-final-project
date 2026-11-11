"""Round 50b scoring (r49_score with runs/r50b): runs/r50/labels_clips.json (blind, A-I per item) + blind_key.json -> per arm counts,
per route (remove / insert) and side. Rule (pre-registered): L correct >= S + 4 of 27, lenient and strict reported."""
import json
from pathlib import Path
O = Path("/path/to/project/runs/r50b")
lab, key = json.load(open(O / "labels_clips.json")), json.load(open(O / "blind_key.json"))
items = json.load(open(O / "items.json"))
ARMS = ("S", "L", "O")


def arm(it, i):
    return key[it][chr(65 + i)].split("_s")[0]


for mode in ("lenient", "strict"):
    tot = {a: 0 for a in ARMS}
    grp = {}
    per = {}
    for it, s in lab.items():
        if it.startswith("_"):
            continue
        assert len(s) == 9, it
        v = items[it]
        row = {a: 0 for a in ARMS}
        for i, ch in enumerate(s):
            ok = ch == "c" or (ch == "s" and mode == "lenient")
            a = arm(it, i)
            row[a] += ok
            tot[a] += ok
            for g in (v["kind"], f"{v['kind']}-{v['side']}"):
                grp.setdefault(g, {x: 0 for x in ARMS})[a] += ok
        per[it] = row
    n = 3 * len(per)
    ok = tot["L"] >= tot["S"] + 4
    print(f"{mode}: S {tot['S']}/{n}  L {tot['L']}/{n}  O {tot['O']}/{n}  rule L >= S + 4: {tot['L']} >= {tot['S'] + 4}"
          f" -> {'PASS' if ok else 'FAIL'}")
    for g, r in sorted(grp.items()):
        m = 3 * sum(1 for it in per if g in (items[it]["kind"], f"{items[it]['kind']}-{items[it]['side']}"))
        print(f"  {g:14s} S {r['S']}/{m}  L {r['L']}/{m}  O {r['O']}/{m}")
    if mode == "lenient":
        for it, r in per.items():
            print(f"  {it:9s} {items[it]['kind']:6s} {items[it]['side']:4s} S {r['S']} L {r['L']} O {r['O']}   "
                  f"{lab[it]} -> {''.join(arm(it, i)[0] for i in range(9))}")
