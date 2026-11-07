"""Round 32 P1: automatic perception step aimed at the oracle line (T1 is its upper bound). One change vs A0: where the scene
line comes from. Qwen3.5-27B, thinking off.
  S1  scene line: 12 frames spread over the 3 s before the switch (the prefix an editor also has), with a prompt that makes
      the model compare frames object by object for small and slow motion (rotation, growth, direction), then write the
      usual one-sentence scene line. Cached in runs/r31/pred/S1.json (full answer; the line is the last 'A fixed camera' sentence).
  P1  A0 prompt + the same 6 window frames as A0, with the S1 line in place of the round-31 scene line -> runs/r31/pred/P1_H.json.
Usage (venv cosmos25): python r32_perceive.py [k/n]"""
import json
import re
import sys
from pathlib import Path

R = Path("/path/to/project")
QM = ("You see 12 frames, in time order, spread over the last 3 seconds of a video filmed by a fixed camera.\n"
      "Step 1. List every visible object (one short line each). For each one, compare its position, orientation, size and "
      "shape in the FIRST frame and in the LAST frame, and in the last few frames, and say whether it is still, or moving and "
      "how: sliding or rolling (which direction, toward what), falling, rising, rotating on a base (slow turning counts: look "
      "at labels, handles, faces and edges), growing or shrinking, being poured, burning. Say if two objects are moving apart "
      "or toward each other. Say what is touching what in the last frame.\n"
      "Step 2. Write ONE sentence that starts with 'A fixed camera films', names the setting and every visible object, and says "
      "what is moving right now and in which direction. Do not guess what will happen next.")


def line(t):
    s = re.findall(r"A fixed camera films[^\n]*", t)
    return s[-1].strip() if s else t.strip().splitlines()[-1]


def main():
    k, m = map(int, sys.argv[1].split("/")) if len(sys.argv) > 1 else (0, 1)
    sys.path.insert(0, str(R / "scripts"))
    import r31_predict as P
    items = [(n, f) for i, (n, f) in enumerate(P.h_items()) if i % m == k]
    _, done = P.cache("P1_H")
    items = [x for x in items if x[0] not in done]
    vlm = P.VLM("qwen35")
    V = {n: P.read(f, (640, 360)) for n, f in items}
    sfx = "" if m == 1 else f".s{k}"
    s1 = P.run("S1" + sfx, items, lambda n, f: vlm.ask([P.im(V[n][int(round(P.SW * j / 11))]) for j in range(12)], QM, max_new=900))
    q = lambda n: P.Q.format(n=6, span="the first 0.5 seconds", scene=line(s1[n]))  # noqa: E731
    P.run("P1_H" + sfx, items, lambda n, f: vlm.ask([P.im(V[n][P.win_idx(j)]) for j in P.KS6], q(n)))


if __name__ == "__main__":
    main()
