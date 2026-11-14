"""Round 67b scoring: one rater, one session, all methods (runs/r67b/labels.json + blind_key.json; rater 2 too).
Rules (pre-registered): Bernini: L42 >= X + 3 of 27; ROSE: L >= X + 4 of 36 (removals, all seeds) + seed-42 match of 12.
Consistency: Kiwi s42 here vs round 67 (same rater)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

O = C.R / "runs/r67b"
G = {"all": lambda v: True, "remove": lambda v: v["kind"] == "remove", "insert": lambda v: v["kind"] == "insert",
     "remove-hit": lambda v: v["side"] == "hit", "remove-null": lambda v: v["side"] == "null",
     "insert-on": lambda v: v["side"] == "on", "insert-off": lambda v: v["side"] == "off"}


def load(f, key):
    lab = json.load(open(f))
    cl = {}
    for i, L in lab.items():
        if i.startswith("_"):
            continue
        assert set(L) == set(key[i]), (i, sorted(L), sorted(key[i]))
        for letter, ch in L.items():
            m, s = key[i][letter].split("_s")
            cl[(m, i, int(s))] = ch
            if int(s) == 42:
                cl[(m + "42", i, 42)] = ch
    return cl


def table(cl, its, title):
    methods = ["L42", "bernini", "kiwi", "rose42", "L", "rose"]
    out = {}
    for mode, ok in (("lenient", "cs"), ("strict", "c")):
        print(f"\n{title} {mode}")
        print(f"{'group':12s}" + "".join(f"{m:>9s}" for m in methods))
        out[mode] = {}
        for g, f in G.items():
            row = {}
            for m in methods:
                ks = [k for k in cl if k[0] == m and f(its[k[1]])]
                if m in ("L", "rose"):
                    ks = [k for k in ks if its[k[1]]["kind"] == "remove"]
                row[m] = (sum(cl[k] in ok for k in ks), len(ks))
            out[mode][g] = row
            print(f"{g:12s}" + "".join(f"{f'{a}/{n}' if n else '-':>9s}" for a, n in row.values()))
        r = out[mode]["all"]
        rm = out[mode]["remove"]
        print(f"  Bernini rule: L42 {r['L42'][0]} >= {r['bernini'][0]} + 3: {'PASS' if r['L42'][0] >= r['bernini'][0] + 3 else 'FAIL'}")
        print(f"  ROSE rule: L {rm['L'][0]} >= {rm['rose'][0]} + 4 (of 36): {'PASS' if rm['L'][0] >= rm['rose'][0] + 4 else 'FAIL'};"
              f" seed 42: L {rm['L42'][0]} vs ROSE {rm['rose42'][0]} (of 12)")
    return out


def main():
    its = C.items()
    key = json.load(open(O / "blind_key.json"))
    res = {}
    for name, f in (("rater1", O / "labels.json"), ("rater2", O / "labels_rater2.json")):
        cl = load(f, key)
        res[name] = table(cl, its, name)
        k67 = load(C.R / "runs/r67/labels.json", json.load(open(C.R / "runs/r67/blind_key.json")))
        a = sum(k67[k] in "cs" for k in k67 if k[0] == "kiwi42")
        b = sum(cl[k] in "cs" for k in cl if k[0] == "kiwi42")
        print(f"  consistency: Kiwi s42 lenient here {b} vs round 67 {a}")
    json.dump(res, open(O / "score.json", "w"), indent=1)


if __name__ == "__main__":
    main()
