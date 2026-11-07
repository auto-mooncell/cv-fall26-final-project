"""Round 33 arms on set H (venv cosmos25, Qwen3.5-27B, thinking off, the same 6 A0 window frames). One change per arm vs its base.
  C1  = T1 (oracle scene line) + calibration instruction (most likely outcome, add nothing unneeded, check capacity /
        material / support / gaps).
  C2  = T1 + 3 worked examples (text) from round-28 items, which are disjoint from H.
  C3  = A0 (VLM scene line) + the C1 calibration instruction: does calibration help without the oracle?
  M1  = A0 + a measured-motion paragraph from optical flow (scripts/r33_flow.py -> runs/r33/flow_text.json).
  M2  = M1 + the C1 calibration instruction (only run if M1 and C3 are both done).
Usage: python r33_arms.py C1,C2 [k/n]  -> runs/r31/pred/<arm>_H[.s<k>].json"""
import json
import sys
from pathlib import Path

R = Path("/path/to/project")
CAL = (" Give the single most likely outcome, as it would really happen with ordinary objects. Do not add events that "
       "are not needed: if nothing will hit, fall, tip, spill or break, say that it does not. Before answering, check: "
       "will a container that is already full overflow; would a falling, struck or loaded object break (ceramic, glass) "
       "or not (rubber, paper, plastic, cloth); what supports each object and is that support being removed; does a gap "
       "or obstacle stop a chain of contacts; does something that is turning or pouring simply keep doing so.")
EX = ("A_duck_hit", "B_box_front", "A_stack_release")
BOX = "The ball rolls into the cardboard box and is stopped by it or bounces back; the box stays in place."


def examples():
    out = []
    for n in EX:
        d = R / "runs/r28/inputs" / n
        real = json.load(open(d / "meta.json"))["real"] if n.startswith("A_") else BOX
        out.append(f"Scene: {(d / 'prompt.txt').read_text().strip()}\nWhat happened next: {real}")
    return ("Here are three examples of scenes and what really happened next in them:\n\n" + "\n\n".join(out) +
            "\n\nNow the video you see.\n")


def main():
    arms = sys.argv[1].split(",")
    k, m = map(int, sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1)
    sys.path.insert(0, str(R / "scripts"))
    import r31_predict as P
    from r32_oracle import ORACLE
    scene = json.load(open(R / "runs/r31/pred/scene.json"))
    flow = json.load(open(R / "runs/r33/flow_text.json")) if any(a.startswith("M") for a in arms) else {}
    items = [(n, f) for i, (n, f) in enumerate(P.h_items()) if i % m == k]
    vlm = P.VLM("qwen35")
    V = {}
    base = lambda s: P.Q.format(n=6, span="the first 0.5 seconds", scene=s)  # noqa: E731
    ex = examples()
    prompt = {
        "C1": lambda n: base(ORACLE[n[2:6]]) + CAL,
        "C2": lambda n: ex + base(ORACLE[n[2:6]]),
        "C3": lambda n: base(scene[n]) + CAL,
        "M1": lambda n: base(scene[n]).replace("\nPredict", "\n" + flow[n] + "\nPredict"),
        "M2": lambda n: base(scene[n]).replace("\nPredict", "\n" + flow[n] + "\nPredict") + CAL,
    }
    for a in arms:
        _, done = P.cache(f"{a}_H")
        todo = [x for x in items if x[0] not in done]

        def fn(n, f):
            if n not in V:
                V.clear()
                V[n] = P.read(f, (640, 360))
            return vlm.ask([P.im(V[n][P.win_idx(j)]) for j in P.KS6], prompt[a](n))
        P.run(f"{a}_H" if m == 1 else f"{a}_H.s{k}", todo, fn)


if __name__ == "__main__":
    main()
