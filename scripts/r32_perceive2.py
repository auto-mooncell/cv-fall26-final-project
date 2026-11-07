"""Round 32 P2: automatic perception step (P1 with the state anchored at the switch) aimed at the oracle line (T1 is its upper bound). One change vs A0: where the scene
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
QM = ("Images 1-6 are spread over the 3 seconds before the moment of interest; images 7-12 are the last 0.5 seconds up to "
      "that moment (image 12 is the moment itself). A fixed camera.\n"
      "Step 1. Describe the state in image 12: every visible object, what holds or supports it, what has already been let "
      "go, and what touches what.\n"
      "Step 2. Say what is moving in images 7-12 and in which direction (falling, rolling, sliding, rising, swinging, being "
      "poured or lowered). This is the motion that matters; earlier phases in images 1-6 are over.\n"
      "Step 3. Use images 1-6 only to notice slow changes too small to see within 0.5 s: something turning on a base "
      "(compare labels, handles, faces, edges in image 1 and image 12), growing or shrinking, a liquid level changing.\n"
      "Step 4. Write ONE sentence that starts with 'A fixed camera films', names the setting and every visible object, and "
      "says what is moving right now (image 12) and in which direction. Do not guess what will happen next.")


def line(t):
    s = re.findall(r"A fixed camera films[^\n]*", t)
    return s[-1].strip() if s else t.strip().splitlines()[-1]


def main():
    k, m = map(int, sys.argv[1].split("/")) if len(sys.argv) > 1 else (0, 1)
    sys.path.insert(0, str(R / "scripts"))
    import r31_predict as P
    items = [(n, f) for i, (n, f) in enumerate(P.h_items()) if i % m == k]
    _, done = P.cache("P2_H")
    items = [x for x in items if x[0] not in done]
    vlm = P.VLM("qwen35")
    V = {n: P.read(f, (640, 360)) for n, f in items}
    sfx = "" if m == 1 else f".s{k}"
    early = lambda v: [v[int(round(j * (P.SW - 15) / 5))] for j in range(6)]  # noqa: E731  0 .. 2.5 s
    s1 = P.run("S2" + sfx, items, lambda n, f: vlm.ask([P.im(x) for x in early(V[n])] + [P.im(V[n][P.win_idx(j)]) for j in P.KS6], QM, max_new=900))
    q = lambda n: P.Q.format(n=6, span="the first 0.5 seconds", scene=line(s1[n]))  # noqa: E731
    P.run("P2_H" + sfx, items, lambda n, f: vlm.ask([P.im(V[n][P.win_idx(j)]) for j in P.KS6], q(n)))


if __name__ == "__main__":
    main()
