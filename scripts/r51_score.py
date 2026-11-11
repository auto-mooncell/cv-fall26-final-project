"""Round 51b scoring: blind labels of the baselines (runs/r51/labels_baselines.json + blind_key.json) next to the round
49 / 50a / 50b labels of S / L / O. Counts per method out of 81 (27 edits x 3 seeds; Copy's single label counts for all
three seeds; Copy has no removals, VOID only removals). Rules (pre-registered): L >= X + 8 of 81; VOID: L_removals >=
VOID + 4 of 36. Lenient (c, s) and strict (c). -> printed table + runs/r51/score.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402


def ours():
    out = {}
    for rnd, d in C.ROUNDS.items():
        lab, key = json.load(open(d / "labels_clips.json")), json.load(open(d / "blind_key.json"))
        for it, s in lab.items():
            if it.startswith("_"):
                continue
            for j, ch in enumerate(s):
                a, sd = key[it][chr(65 + j)].split("_s")
                out[(a, f"{rnd}_{it}", int(sd))] = ch
    return out


def base():
    lab, key = json.load(open(C.O / "labels_baselines.json")), json.load(open(C.O / "blind_key.json"))
    out = {}
    for i, s in lab.items():
        if i.startswith("_"):
            continue
        for j, ch in enumerate(s):
            m, sd = key[i][chr(65 + j)].split("_s")
            if m == "copy":
                for k in C.SEEDS:
                    out[("Copy", i, k)] = ch
            else:
                out[({"vace": "VACE", "kiwi": "Kiwi", "void": "VOID"}[m], i, int(sd))] = ch
    return out


def main():
    its = C.items()
    lab = {**ours(), **base()}
    methods = ["S", "L", "O", "Copy", "VACE", "Kiwi", "VOID"]
    groups = {"all": lambda v: True, "remove": lambda v: v["kind"] == "remove", "insert": lambda v: v["kind"] == "insert",
              "remove-hit": lambda v: v["side"] == "hit", "remove-null": lambda v: v["side"] == "null",
              "insert-on": lambda v: v["side"] == "on", "insert-off": lambda v: v["side"] == "off"}
    rounds = {"r49": "r49", "r50a": "r50", "r50b": "r50b"}
    res = {}
    for mode, ok in (("lenient", "cs"), ("strict", "c")):
        res[mode] = {}
        print(f"\n{mode}")
        print(f"{'group':12s}" + "".join(f"{m:>11s}" for m in methods))
        for gname, gf in list(groups.items()) + [(r, None) for r in rounds]:
            row = {}
            for m in methods:
                ks = [k for k in lab if k[0] == m and (gf(its[k[1]]) if gf else its[k[1]]["round"] == rounds[gname])]
                row[m] = (sum(lab[k] in ok for k in ks), len(ks))
            res[mode][gname] = row
            print(f"{gname:12s}" + "".join(f"{f'{a}/{n}' if n else '-':>11s}" for a, n in row.values()))
    L = res["lenient"]["all"]["L"][0]
    print("\nrules (lenient): " + ", ".join(f"L {L} >= {m} {res['lenient']['all'][m][0]} + 8: "
                                            f"{'PASS' if L >= res['lenient']['all'][m][0] + 8 else 'FAIL'}"
                                            for m in ("Copy", "VACE", "Kiwi") if res["lenient"]["all"][m][1]))
    Lr, V = res["lenient"]["remove"]["L"][0], res["lenient"]["remove"]["VOID"][0]
    print(f"VOID rule: L removals {Lr} >= VOID {V} + 4: {'PASS' if Lr >= V + 4 else 'FAIL'}")
    print("note: Copy is counted on 15 inserts x 3 = 45, VOID on 12 removals x 3 = 36; compare within their groups")
    json.dump(res, open(C.O / "score.json", "w"), indent=1)


if __name__ == "__main__":
    main()
