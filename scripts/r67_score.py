"""Round 67 scoring: blind labels runs/r67/labels.json (per edit: letter -> c / w / s) + runs/r67/blind_key.json.
Amendment 11-13: Bernini and the Kiwi anchor on seed 42 only, matched per edit to our seed-42 clips (L of rounds 49 /
50a / 50b), counts of 27; ROSE on all 3 seeds (of 36) and its seed-42 match (of 12).
Rules: Bernini: L42 >= X + 3 of 27; ROSE: L 32 >= X + 4 of 36; anchor drift if |Kiwi42 - Kiwi42 (round-51 labels)| > 2.
Lenient = c or s, strict = c. -> printed table + runs/r67/score.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402
import r51_score as RS  # noqa: E402  (ours(): round 49 / 50a / 50b labels of S / L / O)

R67 = C.R / "runs/r67"
GROUPS = {"all": lambda v: True, "remove": lambda v: v["kind"] == "remove", "insert": lambda v: v["kind"] == "insert",
          "remove-hit": lambda v: v["side"] == "hit", "remove-null": lambda v: v["side"] == "null",
          "insert-on": lambda v: v["side"] == "on", "insert-off": lambda v: v["side"] == "off"}


def main():
    its = C.items()
    lab, key = json.load(open(R67 / "labels.json")), json.load(open(R67 / "blind_key.json"))
    cl = {}
    for i, L in lab.items():
        if i.startswith("_"):
            continue
        assert set(L) == set(key[i]), (i, sorted(L), sorted(key[i]))
        for letter, ch in L.items():
            assert ch in "cws", (i, letter, ch)
            m, s = key[i][letter].split("_s")
            cl[(m, i, int(s))] = ch
    assert set(i for i in lab if not i.startswith("_")) == set(its), "every edit labelled"
    # round-51 labels of the same Kiwi clips (anchor)
    l51, k51 = json.load(open(C.O / "labels_baselines.json")), json.load(open(C.O / "blind_key.json"))
    for i, s in l51.items():
        if i.startswith("_"):
            continue
        for j, ch in enumerate(s):
            m, sd = k51[i][chr(65 + j)].split("_s")
            if m == "kiwi" and int(sd) == 42:
                cl[("kiwi51", i, 42)] = ch
    for (a, i, s), ch in RS.ours().items():
        if a == "L":
            cl[("L", i, s)] = ch
    for k, ch in list(cl.items()):
        if k[0] in ("L", "rose") and k[2] == 42:
            cl[(k[0] + "42", k[1], 42)] = ch
    methods = ["L42", "bernini", "kiwi", "kiwi51", "rose42", "rose", "L"]
    res = {}
    for mode, ok in (("lenient", "cs"), ("strict", "c")):
        res[mode] = {}
        print(f"\n{mode}")
        print(f"{'group':12s}" + "".join(f"{m:>10s}" for m in methods))
        for g, f in GROUPS.items():
            row = {}
            for m in methods:
                ks = [k for k in cl if k[0] == m and f(its[k[1]])]
                row[m] = (sum(cl[k] in ok for k in ks), len(ks))
            res[mode][g] = row
            print(f"{g:12s}" + "".join(f"{f'{a}/{n}' if n else '-':>10s}" for a, n in row.values()))
    ks = [k[1] for k in cl if k[0] == "kiwi51"]
    agree = sum((cl[("kiwi", i, 42)] in "cs") == (cl[("kiwi51", i, 42)] in "cs") for i in ks)
    le = res["lenient"]
    L42, B, K, K51 = (le["all"][m][0] for m in ("L42", "bernini", "kiwi", "kiwi51"))
    Lrm, Ro, Lrm42, Ro42 = (le["remove"][m][0] for m in ("L", "rose", "L42", "rose42"))
    rules = {"bernini": f"L42 {L42} >= Bernini {B} + 3 (of 27): {'PASS' if L42 >= B + 3 else 'FAIL'}",
             "rose": f"L removals {Lrm} >= ROSE {Ro} + 4 (of 36): {'PASS' if Lrm >= Ro + 4 else 'FAIL'}; "
                     f"seed 42: L {Lrm42} vs ROSE {Ro42} (of 12)",
             "anchor": f"Kiwi seed 42 now {K} vs round-51 {K51}: {'ok' if abs(K - K51) <= 2 else 'DRIFT'}; "
                       f"per-clip lenient agreement {agree}/{len(ks)}"}
    print("\n" + "\n".join(f"{k}: {v}" for k, v in rules.items()))
    res["rules"] = rules
    json.dump(res, open(R67 / "score.json", "w"), indent=1)


if __name__ == "__main__":
    main()
