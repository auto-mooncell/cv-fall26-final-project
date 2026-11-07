"""Round 34 M3: A0 + the motion-trace image (runs/r34/trace/<item>.png, scripts/r34_trace.py) as a 7th image with one
sentence that explains it. Everything else as A0: Qwen3.5-27B, thinking off, the VLM scene line, the 6 window frames.
Usage (venv cosmos25): python r34_m3.py [k/n] -> runs/r31/pred/M3_H[.s<k>].json"""
import json
import sys
from pathlib import Path

from PIL import Image

R = Path("/path/to/project")
TS = ("The 7th image is the last frame with drawn motion traces: each coloured line follows a point on a moving object over "
      "the last 3 seconds, from blue (3 seconds ago) to red (now); the red dot is where the point is now. A curved line "
      "means turning; an object with no lines did not move. ")


def main():
    k, m = map(int, sys.argv[1].split("/")) if len(sys.argv) > 1 else (0, 1)
    sys.path.insert(0, str(R / "scripts"))
    import r31_predict as P
    scene = json.load(open(R / "runs/r31/pred/scene.json"))
    items = [(n, f) for i, (n, f) in enumerate(P.h_items()) if i % m == k]
    _, done = P.cache("M3_H")
    items = [x for x in items if x[0] not in done]
    vlm = P.VLM("qwen35")

    def fn(n, f):
        v = P.read(f, (640, 360))
        tr = Image.open(R / "runs/r34/trace" / f"{n}.png").convert("RGB").resize((640, 360))
        q = P.Q.format(n=6, span="the first 0.5 seconds", scene=scene[n]).replace("You see 6 frames", "You see 6 frames")
        q = q.replace("\nPredict", "\n" + TS + "\nPredict")
        return vlm.ask([P.im(v[P.win_idx(j)]) for j in P.KS6] + [tr], q)
    P.run("M3_H" if m == 1 else f"M3_H.s{k}", items, fn)


if __name__ == "__main__":
    main()
