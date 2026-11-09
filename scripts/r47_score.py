"""Round 47 stage B scoring: runs/r47/labels_clips.json (blind, A-I per item) + blind_key.json -> per arm counts."""
import json
from pathlib import Path
O = Path("/path/to/project/runs/r47")
lab, key = json.load(open(O / "labels_clips.json")), json.load(open(O / "blind_key.json"))
side = {k: v["side"] for k, v in json.load(open(O / "contact.json")).items()}
for mode in ("lenient", "strict"):
    tot = {a: {"on": 0, "off": 0} for a in ("S", "PF4", "O")}
    per = {}
    for it, s in lab.items():
        if it.startswith("_"):
            continue
        assert len(s) == 9, it
        row = {a: 0 for a in tot}
        for i, ch in enumerate(s):
            a = key[it][chr(65 + i)].split("_s")[0]
            ok = ch == "c" or (ch == "s" and mode == "lenient")
            row[a] += ok
            tot[a][side[it]] += ok
        per[it] = row
    print(mode, {a: (v["on"] + v["off"], v["on"], v["off"]) for a, v in tot.items()}, "(total /54, on /30, off /24)")
    if mode == "lenient":
        for it, r in per.items():
            print(f"  {it:9s} {side[it]:3s} S {r['S']} PF4 {r['PF4']} O {r['O']}")
