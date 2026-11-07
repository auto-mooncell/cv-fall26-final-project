"""Round 32 diagnosis, my labels per set-H scenario (from runs/r31/hsheets, written before crossing with judge labels).
P = the VLM scene line (runs/r31/pred/scene.json) vs the input frames:
    ok | motion (a motion / state the outcome depends on is missed or wrong) | name (object misnamed, motion right)
V = can the outcome be inferred from the input window at all:
    yes | partly (slow cue, agent action or several plausible outcomes) | no (hidden object or event onset not visible)
Usage: python3 r32_diag_labels.py  -> runs/r32/diag_labels.json and a cross-table with runs/r31/pred/judge.json"""
import json
from pathlib import Path

L = {
 "0005": ("ok", "no", "hidden ball behind the card; card onset not visible"),
 "0017": ("ok", "yes", ""),
 "0020": ("ok", "yes", ""),
 "0023": ("ok", "yes", ""),
 "0032": ("motion", "yes", "balls already moving apart, scene says toward each other"),
 "0038": ("motion", "partly", "slow inflation missed"),
 "0041": ("ok", "yes", ""),
 "0044": ("ok", "partly", "tear vs keep twisting"),
 "0047": ("name", "yes", "domino called a tea-bag tag"),
 "0050": ("ok", "yes", "needs the gap"),
 "0053": ("ok", "yes", ""),
 "0062": ("ok", "yes", ""),
 "0065": ("ok", "yes", ""),
 "0068": ("ok", "yes", ""),
 "0071": ("ok", "yes", ""),
 "0074": ("motion", "partly", "slow turntable rotation missed"),
 "0077": ("ok", "yes", ""),
 "0080": ("ok", "yes", ""),
 "0083": ("motion", "partly", "slow turntable rotation missed"),
 "0086": ("ok", "yes", ""),
 "0089": ("ok", "yes", ""),
 "0092": ("ok", "yes", ""),
 "0095": ("motion", "partly", "domino carried on turntable missed"),
 "0098": ("ok", "yes", ""),
 "0101": ("motion", "partly", "wrong object moving (magnet, not wrench)"),
 "0104": ("ok", "no", "marble not yet in view"),
 "0107": ("ok", "yes", ""),
 "0110": ("motion", "yes", "match already in the water in the last frame, scene says held above"),
 "0113": ("ok", "yes", "flame touching balloon is seen"),
 "0116": ("ok", "partly", "lowered vs dropped"),
 "0119": ("motion", "partly", "slow turntable rotation missed"),
 "0122": ("ok", "yes", ""),
 "0125": ("ok", "yes", ""),
 "0128": ("ok", "partly", "release is an agent action"),
 "0131": ("ok", "yes", ""),
 "0134": ("ok", "yes", ""),
 "0137": ("name", "yes", "paper called cloth"),
 "0140": ("name", "yes", "burning paper called a metallic object"),
 "0143": ("name", "yes", "potato called a wooden object"),
 "0146": ("ok", "yes", ""),
 "0152": ("ok", "partly", "into the box vs past it"),
 "0155": ("ok", "partly", "where it stops"),
 "0158": ("motion", "partly", "cloth already starting to fall, scene says backdrop"),
 "0164": ("ok", "yes", ""),
 "0167": ("motion", "partly", "slow turntable rotation missed"),
 "0170": ("motion", "no", "basket being lifted, scene says weight descending; hidden ball"),
 "0173": ("ok", "yes", ""),
 "0176": ("ok", "yes", ""),
 "0179": ("motion", "yes", "directions wrong (balls move opposite ways)"),
 "0185": ("ok", "yes", ""),
 "0188": ("ok", "yes", ""),
 "0191": ("ok", "yes", ""),
 "0194": ("motion", "yes", "green card also descending, scene says stationary"),
 "0197": ("motion", "partly", "ball direction at the switch ambiguous, scene says left to right"),
}
R = Path("/path/to/project")

if __name__ == "__main__":
    J = json.load(open(R / "runs/r31/pred/judge.json"))
    names = sorted(J["A0_H"])
    lab = {n: L[n[2:6]] for n in names}
    (R / "runs/r32").mkdir(exist_ok=True)
    json.dump({n: {"P": a, "V": b, "note": c} for n, (a, b, c) in lab.items()}, open(R / "runs/r32/diag_labels.json", "w"), indent=1)
    V = ["A0_H", "A1_H", "A2_H", "A3_H", "A4_H", "A5_H"]
    def acc(group):
        if not group:
            return "-"
        a0 = sum(J["A0_H"][n][0] == "correct" for n in group)
        allv = sum(J[v][n][0] == "correct" for v in V for n in group) / len(V)
        best = sum(any(J[v][n][0] == "correct" for v in V) for n in group)
        return f"n={len(group):2d}  A0 {a0}/{len(group)} ({100*a0/len(group):.0f}%)  mean-of-6 {100*allv/len(group):.0f}%  best-of-6 {100*best/len(group):.0f}%"
    print("all            ", acc(names))
    for p in ("ok", "name", "motion"):
        print(f"P={p:7s}      ", acc([n for n in names if lab[n][0] == p]))
    for v in ("yes", "partly", "no"):
        print(f"V={v:7s}      ", acc([n for n in names if lab[n][1] == v]))
    clean = [n for n in names if lab[n][0] in ("ok", "name") and lab[n][1] == "yes"]
    print("P ok/name & V yes", acc(clean))
    print("\nclean items wrong in A0:")
    for n in clean:
        if J["A0_H"][n][0] != "correct":
            print(" ", n[2:], J["A0_H"][n][0], "|", json.load(open(R / "runs/r31/pred/A0_H.json"))[n][:200].replace("\n", " "))
