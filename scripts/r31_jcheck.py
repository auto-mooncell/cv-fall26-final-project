"""Round 31 part A: print 40 random judge labels (seed 31) with reference and prediction for the hand check, plus the summary
table per variant and per-item agreement across variants. No GPU."""
import json
import random
from pathlib import Path

R = Path("/path/to/project")
O = R / "runs/r31/pred"
BOX = "The ball rolls into the cardboard box and is stopped by it or bounces back; the box stays in place."
CUP = "The ball rolls into the paper cup and knocks it over or pushes it away."


def main():
    J = json.load(open(O / "judge.json"))
    ref = {"H": json.load(open(O / "ref.json")), "R": {}}
    for d in sorted((R / "runs/r28/inputs").iterdir()):
        if d.name.startswith("A_"):
            ref["R"][d.name] = json.load(open(d / "meta.json"))["real"]
        elif d.name.startswith("B_"):
            ref["R"][d.name] = BOX if d.name.startswith("B_box") else CUP
    for k in sorted(J):
        labs = [v[0] for v in J[k].values()]
        n = len(labs)
        print(f"{k}: n={n} correct={labs.count('correct')} partly={labs.count('partly')} wrong={labs.count('wrong')} "
              f"?={labs.count('?')} -> {100 * labs.count('correct') / max(1, n):.0f}% correct, "
              f"{100 * (labs.count('correct') + 0.5 * labs.count('partly')) / max(1, n):.0f}% with half partly")
    pool = [(k, n) for k in sorted(J) for n in sorted(J[k])]
    random.Random(31).shuffle(pool)
    print("\n==== 40 random labels ====")
    for i, (k, n) in enumerate(pool[:40]):
        preds = json.load(open(O / f"{k}.json"))
        p = preds[n].split("Prediction:")[-1].strip()
        print(f"\n[{i}] {k} {n}\n REF: {ref[k[-1]][n]}\n PRED: {p[:400]}\n JUDGE: {J[k][n][1]}")


if __name__ == "__main__":
    main()
