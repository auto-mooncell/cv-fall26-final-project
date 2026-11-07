"""Round 35 A arms on set H (venv cosmos25, Qwen3.5-27B, thinking off).
  A0n = A0 without the scene line (6 window frames only).
  M4  = M3 without the scene line (6 frames + the round-34 trace image + the trace sentence).
  M5  = A0 with the scene line written in step S3 by the VLM from the 6 frames + the trace image; prediction sees 6 frames.
Usage: python r35_arms.py A0n,M4,M5 [k/n] -> runs/r31/pred/{N0,M4,M5}_H[.s<k>].json (A0n is stored as N0), S3 lines in S3.json"""
import json
import sys
from pathlib import Path

from PIL import Image

R = Path("/path/to/project")
TS = ("The 7th image is the last frame with drawn motion traces: each coloured line follows a point on a moving object over "
      "the last 3 seconds, from blue (3 seconds ago) to red (now); the red dot is where the point is now. A curved line "
      "means turning; an object with no lines did not move. ")
QS3 = ("You see 6 frames, in time order, from 0.5 seconds of a video filmed by a fixed camera, and a 7th image. " + TS +
       "Traces on a plain wall can be lighting changes, not motion.\nWrite ONE sentence that starts with 'A fixed camera "
       "films' and names the setting and every visible object with its position, and says which objects are moving right "
       "now and how (direction, turning, falling, rising), using the traces where the frames are unclear. Do not guess "
       "what will happen next.")


def main():
    arms = sys.argv[1].split(",")
    k, m = map(int, sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1)
    sys.path.insert(0, str(R / "scripts"))
    import r31_predict as P
    from r32_perceive import line
    items = [(n, f) for i, (n, f) in enumerate(P.h_items()) if i % m == k]
    vlm = P.VLM("qwen35")
    qn = P.Q.replace(" Scene: {scene}", "").format(n=6, span="the first 0.5 seconds")
    V = {}

    def frames(n, f):
        if n not in V:
            V.clear()
            V[n] = P.read(f, (640, 360))
        return [P.im(V[n][P.win_idx(j)]) for j in P.KS6]

    def trace(n):
        return Image.open(R / "runs/r34/trace" / f"{n}.png").convert("RGB").resize((640, 360))
    sfx = "" if m == 1 else f".s{k}"
    for a in arms:
        if a == "A0n":
            _, done = P.cache("N0_H")
            P.run("N0_H" + sfx, [x for x in items if x[0] not in done], lambda n, f: vlm.ask(frames(n, f), qn))
        elif a == "M4":
            _, done = P.cache("M4_H")
            P.run("M4_H" + sfx, [x for x in items if x[0] not in done],
                  lambda n, f: vlm.ask(frames(n, f) + [trace(n)], qn.replace("\nPredict", "\n" + TS + "\nPredict")))
        elif a == "M5":
            _, done = P.cache("M5_H")
            todo = [x for x in items if x[0] not in done]
            s3 = P.run("S3" + sfx, todo, lambda n, f: vlm.ask(frames(n, f) + [trace(n)], QS3))
            P.run("M5_H" + sfx, todo, lambda n, f: vlm.ask(frames(n, f), P.Q.format(n=6, span="the first 0.5 seconds",
                                                                                     scene=line(s3[n]))))


if __name__ == "__main__":
    main()
