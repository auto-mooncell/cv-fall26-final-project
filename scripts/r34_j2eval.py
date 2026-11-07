"""Round 34: validate J2 against the r31 judge and score every variant with J2.
Hand labels (mine): the 40 round-31 samples (runs/r31/jcheck.txt; judge labels except my 6 disagreements) and 26 labels on
the 13 round-33 C1 / T1 changed items. Stability: the 11 near-identical C1 / T1 pairs should get the same label."""
import glob
import json
import random
from pathlib import Path

R = Path("/path/to/project")
O = R / "runs/r31/pred"
J1 = json.load(open(O / "judge.json"))
J2 = {}
for f in sorted(glob.glob(str(R / "runs/r34/j2/*.json"))):
    v = Path(f).name.split(".")[0]
    J2.setdefault(v, {}).update(json.load(open(f)))
L = json.load(open(R / "runs/r32/diag_labels.json"))
# my labels on the 40 round-31 samples: same as the r31 judge except these 6
FIX40 = {("A5_H", "0131"): "wrong", ("A2_H", "0140"): "correct", ("A0_H", "0134"): "partly",
         ("A4_H", "0113"): "partly", ("A0_H", "0140"): "correct", ("A5_H", "0077"): "correct"}
MY13 = {"C1_H": {"0032": "correct", "0044": "correct", "0071": "correct", "0131": "correct", "0140": "correct",
                 "0158": "correct", "0185": "correct", "0050": "partly", "0077": "correct", "0095": "wrong",
                 "0107": "correct", "0119": "correct", "0179": "correct"},
        "T1_H": {"0032": "wrong", "0044": "correct", "0071": "correct", "0131": "correct", "0140": "correct",
                 "0158": "correct", "0185": "correct", "0050": "partly", "0077": "correct", "0095": "correct",
                 "0107": "correct", "0119": "correct", "0179": "correct"}}
SAME11 = ["0044", "0071", "0131", "0140", "0158", "0185", "0050", "0077", "0107", "0119", "0179"]


def name(s):
    return next(n for n in J1["A0_H"] if n[2:6] == s)


def main():
    pool = [(k, n) for k in sorted(J1) for n in sorted(J1[k])]
    random.Random(31).shuffle(pool)
    hand = {}
    for k, n in pool[:40]:
        hand[(k, n)] = FIX40.get((k, n[2:6]), J1[k][n][0])
    for k, d in MY13.items():
        for s, lab in d.items():
            hand[(k, name(s))] = lab
    hand = {kn: v for kn, v in hand.items() if kn[0].endswith("_H")}  # J2 covers set H only
    for nm, J in (("r31 judge", J1), ("J2", J2)):
        ex = sum(J[k][n][0] == v for (k, n), v in hand.items())
        bi = sum((J[k][n][0] == "correct") == (v == "correct") for (k, n), v in hand.items())
        st = sum(J["C1_H"][name(s)][0] == J["T1_H"][name(s)][0] for s in SAME11)
        print(f"{nm}: vs my labels exact {ex}/{len(hand)}, correct-vs-not {bi}/{len(hand)}; stability {st}/11")
    N = sorted(J1["A0_H"])
    G = {"all": N, "P motion": [n for n in N if L[n]["P"] == "motion"], "V yes": [n for n in N if L[n]["V"] == "yes"],
         "clean": [n for n in N if L[n]["P"] != "motion" and L[n]["V"] == "yes"]}
    print("\nJ2 correct (partly) per variant")
    print("variant " + "".join(f"{g:>14s}" for g in G))
    for v in sorted(J2):
        if len(J2[v]) < 54:
            print(v, "incomplete", len(J2[v]))
            continue
        print(f"{v:7s} " + "".join(f"{sum(J2[v][n][0] == 'correct' for n in ns):>8d}({sum(J2[v][n][0] == 'partly' for n in ns):2d})/{len(ns):<2d}" for ns in G.values()))


if __name__ == "__main__":
    main()
