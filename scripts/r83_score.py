"""Round 83 scoring (pre-registered): primary = per-row majority of five API rater calls (runs/r82/labels_maj5.json),
key runs/r82/blind_key.json. Rules: Bernini: Z42 >= X + 3 of 27; ROSE: Z >= X + 4 of 36 (removals, three seeds), plus
the seed-42 match of 12. Consistency: L s42 here vs its round-67b majority labels (> 2 apart = rater drift)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402
import r67b_score as S  # noqa: E402  (load: labels + key -> {(method, item, seed): c/w/s} incl. <m>42)

O = C.R / "runs/r83"
G = S.G


def table(cl, its, title):
    methods = ["Z8342", "Z42", "bernini", "kiwi", "L42", "rose42", "Z83", "rose"]
    out = {}
    for mode, ok in (("lenient", "cs"), ("strict", "c")):
        print(f"\n{title} {mode}")
        print(f"{'group':12s}" + "".join(f"{m:>9s}" for m in methods))
        out[mode] = {}
        for g, f in G.items():
            row = {}
            for m in methods:
                ks = [k for k in cl if k[0] == m and f(its[k[1]])]
                if m in ("Z83", "rose"):
                    ks = [k for k in ks if its[k[1]]["kind"] == "remove"]
                row[m] = (sum(cl[k] in ok for k in ks), len(ks))
            out[mode][g] = row
            print(f"{g:12s}" + "".join(f"{f'{a}/{n}' if n else '-':>9s}" for a, n in row.values()))
        a, rm = out[mode]["all"], out[mode]["remove"]
        print(f"  Bernini rule: Z42 {a['Z8342'][0]} >= {a['bernini'][0]} + 3: {'PASS' if a['Z8342'][0] >= a['bernini'][0] + 3 else 'FAIL'}")
        print(f"  ROSE rule: Z {rm['Z83'][0]} >= {rm['rose'][0]} + 4 (of 36): {'PASS' if rm['Z83'][0] >= rm['rose'][0] + 4 else 'FAIL'};"
              f" seed 42: Z {rm['Z8342'][0]} vs ROSE {rm['rose42'][0]} (of 12)")
    return out


def main():
    its = C.items()
    key = json.load(open(O / "blind_key.json"))
    res = {}
    old = S.load(C.R / "runs/r67b/labels_maj5.json", json.load(open(C.R / "runs/r67b/blind_key.json")))
    for name, f in (("majority-of-5", O / "labels_maj5.json"), ("rater1", O / "labels.json")):
        cl = S.load(f, key)
        res[name] = table(cl, its, name)
        a = sum(old[k] in "cs" for k in old if k[0] == "L42")
        b = sum(cl[k] in "cs" for k in cl if k[0] == "L42")
        print(f"  consistency: L s42 lenient here {b} vs round-67b majority {a} ({'DRIFT' if abs(a - b) > 2 else 'ok'})")
    json.dump(res, open(O / "score.json", "w"), indent=1)


if __name__ == "__main__":
    main()
