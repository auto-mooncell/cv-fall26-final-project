"""Headroom audit over rounds 47-50a (blind labels + keys, no new clips): per item, how many of 3 seeds are correct for
the layer text (L / PF4) and for the hand-written outcome O. Text-limited = O >= 2 and L <= 1 (better text would help);
generator-limited = O <= 1 (even the right text fails); fine = L >= 2 and O >= 2. Lenient (c or s) and strict (c)."""
import json
from pathlib import Path

R = Path("/path/to/project/runs")
for rnd in ("r47", "r48", "r49", "r50"):
    O = R / rnd
    lab, key = json.load(open(O / "labels_clips.json")), json.load(open(O / "blind_key.json"))
    for mode, ok in (("lenient", "cs"), ("strict", "c")):
        cls = {"fine": [], "text": [], "gen": [], "other": []}
        tot = {}
        for it, s in lab.items():
            if it.startswith("_"):
                continue
            cnt = {}
            for i, ch in enumerate(s):
                arm = key[it][chr(65 + i)].split("_s")[0]
                arm = "L" if arm in ("PF4", "PF2", "L") else arm
                cnt[arm] = cnt.get(arm, 0) + (ch in ok)
            for a, n in cnt.items():
                tot[a] = tot.get(a, 0) + n
            l, o = cnt.get("L", 0), cnt.get("O", 0)
            c = "gen" if o <= 1 else "text" if l <= 1 else "fine"
            cls[c].append(f"{it}(L{l}/O{o})")
        n = sum(len(v) for v in cls.values())
        print(f"{rnd} {mode}: items {n}, totals {tot}")
        for c in ("text", "gen"):
            print(f"   {c}-limited {len(cls[c])}: {' '.join(cls[c])}")
