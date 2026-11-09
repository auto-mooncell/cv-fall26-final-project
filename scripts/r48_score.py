"""Round 48 stage B scoring: runs/r48/labels_clips.json (blind, A-I per item; _type = secondary on-path type outcome)
+ blind_key.json -> per arm counts, per type. Rule: PF4 correct >= S + 5 of 39 (lenient and strict reported)."""
import json
from pathlib import Path
O = Path("/path/to/project/runs/r48")
lab, key = json.load(open(O / "labels_clips.json")), json.load(open(O / "blind_key.json"))
items = json.load(open(O / "items.json"))
ARMS = ("S", "PF4", "O")


def arm(it, i):
    return key[it][chr(65 + i)].split("_s")[0]


for mode in ("lenient", "strict"):
    tot = {a: {"on": 0, "off": 0} for a in ARMS}
    ty = {}
    per = {}
    for it, s in lab.items():
        if it.startswith("_"):
            continue
        assert len(s) == 9, it
        v = items[it]
        row = {a: 0 for a in ARMS}
        for i, ch in enumerate(s):
            ok = ch == "c" or (ch == "s" and mode == "lenient")
            row[arm(it, i)] += ok
            tot[arm(it, i)][v["side"]] += ok
            if v["side"] == "on":
                ty.setdefault(v["type"], {a: 0 for a in ARMS})[arm(it, i)] += ok
        per[it] = row
    n_on = sum(v["side"] == "on" for k, v in items.items() if k in lab)
    print(mode, {a: (t["on"] + t["off"], t["on"], t["off"]) for a, t in tot.items()},
          f"(total /{9 * len(per)}, on /{3 * 3 * n_on // 3 * 1}, off)")
    print("  per type (on-path, /9 each):", ty)
    print("  rule PF4 >= S + 5 of 39:", sum(tot["PF4"].values()), ">=", sum(tot["S"].values()) + 5,
          "->", "PASS" if sum(tot["PF4"].values()) >= sum(tot["S"].values()) + 5 else "FAIL")
    if mode == "lenient":
        for it, r in per.items():
            print(f"  {it:13s} {items[it]['side']:3s} {items[it]['type']:6s} S {r['S']} PF4 {r['PF4']} O {r['O']}")
sec = {}
for it, s in lab["_type"].items():
    for i, ch in enumerate(s):
        sec.setdefault(items[it]["type"], {a: 0 for a in ARMS})[arm(it, i)] += ch == "y"
print("secondary type outcome yes (on-path, /9 per type):", sec,
      "totals", {a: sum(t[a] for t in sec.values()) for a in ARMS}, "/27")
