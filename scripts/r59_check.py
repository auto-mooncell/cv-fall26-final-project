"""Round 59 checks after unblinding (no relabelling):
1. drift: the round-49/50/50b labels of the same 50-step L clips (runs/<r>/labels_clips.json + blind_key.json) vs the
   round-59 labels of those clips;
2. convention sensitivity: round 49's rule counts 'rides over the object and carries on' as s (lenient c). In round 59 I
   wrote w for clips whose blind note says the mover passes / goes over the block. Recount with those as s, using only
   the blind notes (rows listed below were noted as passing; rows where the block was knocked away stay w)."""
import json
from pathlib import Path

R = Path("/path/to/project/runs")
u = json.load(open(R / "r59/labels59_unblind.json"))
rows = u["rows"]
# 1. drift
agree = n = 0
old_len = new_len = 0
for r in ("r49", "r50", "r50b"):
    old = json.load(open(R / r / "labels_clips.json"))
    key = json.load(open(R / r / "blind_key.json"))
    for x in rows:
        rr, it = x["sheet"].split("_", 1)
        if rr != r or x["arm"] != "L50" or it not in old or it not in key:
            continue
        seed = x["src"].split("_")[1]
        letter = [k for k, v in key[it].items() if v == f"L_{seed}"][0]
        o = old[it]["ABCDEFGHI".index(letter)] if isinstance(old[it], str) else None
        if o is None:
            continue
        n += 1
        agree += (o in "cs") == (x["label"] in "cs")
        old_len += o in "cs"
        new_len += x["label"] in "cs"
print(f"drift: {n} L50 clips with old labels; lenient agreement {agree}/{n}; old lenient {old_len}, round-59 lenient {new_len}")
# 2. sensitivity
passing = {("r49_IM4on", k) for k in range(1, 7)} | {("r50_IM4on", k) for k in (2, 4, 5, 6)} | \
          {("r50b_C6on", k) for k in (1, 4, 6)} | {("r50b_T3on", k) for k in range(1, 7)}
tot = {"L8": 0, "L50": 0}
for x in rows:
    lab = "s" if (x["sheet"], x["row"]) in passing and x["label"] == "w" else x["label"]
    tot[x["arm"]] += lab in "cs"
print("sensitivity (passing-over = s):", tot, "rule L8 >= L50-3:", tot["L8"] >= tot["L50"] - 3)
