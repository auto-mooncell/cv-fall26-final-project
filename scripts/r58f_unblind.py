"""Round 58f unblinding: labels58F.txt + blind58F/key.json -> per-arm lenient (c + s) / strict (c) over the 30 fresh adds,
and the pre-registered rules: C or PS >= K + 4 lenient (adds beat Kiwi); PS >= C + 3 strict (the generator earns its cost
on adds); share of PS-over-C wins that are interaction items (>= 75 % -> route adds by an interaction check).
Label lines: "<nn> <row> <c|s|w>"; interaction lines (labelled blind, per video, from the source and the rows):
"<nn> I <y|n>" = a hand or another object touches / occludes the added object's spot. Writes runs/r58f/labels58F_unblind.json."""
import json
from pathlib import Path

R = Path("/path/to/project/runs/r58f")
its = json.load(open(R / "items.json"))
vids = [v for v in sorted(its) if its[v]["sub"] == "addcam"]
key = json.load(open(R / "blind58F/key.json"))
lab, inter = {}, {}
for ln in open(R / "labels58F.txt"):
    if ln.startswith("#") or not ln.strip():
        continue
    n, row, l = ln.split()[:3]
    v = vids[int(n)]
    if row == "I":
        inter[v] = l == "y"
    else:
        lab[(v, key[v][int(row) - 1])] = l
rank = {"c": 2, "s": 1, "w": 0}
tot = {}
for a in ("K", "C", "PS"):
    ls = [lab[(v, a)] for v in vids]
    tot[a] = {"lenient": sum(l in "cs" for l in ls), "strict": ls.count("c"), "labels": dict(zip(vids, ls))}
    print(f"{a:3s} lenient {tot[a]['lenient']:2d} strict {tot[a]['strict']:2d}", "".join(ls))
best = max(tot["C"]["lenient"], tot["PS"]["lenient"])
r1 = best >= tot["K"]["lenient"] + 4
r2 = tot["PS"]["strict"] >= tot["C"]["strict"] + 3
wins = [v for v in vids if rank[lab[(v, "PS")]] > rank[lab[(v, "C")]]]
loss = [v for v in vids if rank[lab[(v, "PS")]] < rank[lab[(v, "C")]]]
wi = sum(inter.get(v, False) for v in wins)
li = sum(inter.get(v, False) for v in loss)
r3 = bool(wins) and wi / len(wins) >= 0.75
print(f"rule 1 (C or PS >= K + 4 lenient): {r1}; rule 2 (PS >= C + 3 strict): {r2}")
print(f"PS > C on {len(wins)} items ({wi} interaction), PS < C on {len(loss)} ({li} interaction); "
      f"interaction items {sum(inter.values())} of {len(inter)}; rule 3 (wins >= 75 % interaction): {r3}")
json.dump({"totals": tot, "rule_beats_kiwi": r1, "rule_generator_earns": r2, "rule_interaction_routing": r3,
           "ps_wins": wins, "ps_losses": loss, "interaction": inter}, open(R / "labels58F_unblind.json", "w"), indent=1)
