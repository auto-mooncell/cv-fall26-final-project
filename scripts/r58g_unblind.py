"""Round 58g unblinding: runs/r58g/labels58G.txt + blind58G/key.json -> lenient (c + s) / strict (c) per arm on the 10
interaction items (58f blind "I = y" sheets 01 06 07 17 18 20 23 24 25 27) and on the 20 others, and the pre-registered
rules R1 (interaction: CF strict >= C + 2 and CF lenient >= C), R2 (others: CF strict >= C - 1), R3 (interaction: CF strict
>= PS + 2). Label lines "<nn> <row> <c|s|w> [note]"; cause lines "<nn> why <cause>" are copied through.
-> runs/r58g/labels58G_unblind.json"""
import json
from pathlib import Path

O = Path("/path/to/project/runs/r58g")
F = O.parent / "r58f"
its = json.load(open(F / "items.json"))
vids = [v for v in sorted(its) if its[v]["sub"] == "addcam"]
INTER = {vids[i] for i in (1, 6, 7, 17, 18, 20, 23, 24, 25, 27)}
key = json.load(open(O / "blind58G/key.json"))
lab, why = {}, {}
for ln in open(O / "labels58G.txt"):
    if ln.startswith("#") or not ln.strip():
        continue
    p = ln.split()
    v = vids[int(p[0])]
    if p[1] == "why":
        why[v] = " ".join(p[2:])
    else:
        lab[(v, key[v][int(p[1]) - 1])] = p[2]
stats = json.load(open(O / "cf_stats.json"))
out = {}
for grp, vs in (("interaction", [v for v in vids if v in INTER]), ("other", [v for v in vids if v not in INTER]),
                ("all", vids)):
    out[grp] = {}
    for a in ("C", "PS", "CF"):
        ls = [lab[(v, a)] for v in vs]
        out[grp][a] = {"lenient": sum(l in "cs" for l in ls), "strict": ls.count("c"), "n": len(vs)}
        print(f"{grp:12s} {a:3s} lenient {out[grp][a]['lenient']:2d} strict {out[grp][a]['strict']:2d} / {len(vs)}  {''.join(ls)}")
I, Ot = out["interaction"], out["other"]
r1 = I["CF"]["strict"] >= I["C"]["strict"] + 2 and I["CF"]["lenient"] >= I["C"]["lenient"]
r2 = Ot["CF"]["strict"] >= Ot["C"]["strict"] - 1
r3 = r1 and I["CF"]["strict"] >= I["PS"]["strict"] + 2
print(f"R1 (interaction CF >= C + 2 strict, lenient not lower): {r1}; R2 (others CF >= C - 1): {r2}; R3 (CF >= PS + 2): {r3}")
per = {v: {"inter": v in INTER, **{a: lab[(v, a)] for a in ("C", "PS", "CF")}, **stats.get(v, {}), "why": why.get(v)}
       for v in vids}
for v in vids:
    print(f"{vids.index(v):02d} {v:22s} I={int(v in INTER)} C {per[v]['C']} PS {per[v]['PS']} CF {per[v]['CF']} "
          f"overlap_frames {per[v].get('overlap_frames')}  {why.get(v) or ''}")
json.dump({"totals": out, "R1": r1, "R2": r2, "R3": r3, "items": per}, open(O / "labels58G_unblind.json", "w"), indent=1)
