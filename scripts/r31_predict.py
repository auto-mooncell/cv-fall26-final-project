"""Round 31 part A, predictor variants (venv cosmos25: av + transformers 5.22). One change per variant vs A0 (= round 30).
Sets:
  H = 54 held-out Physics-IQ center-view scenarios (data/piq_full, CC BY 4.0; the 12 scenarios used in R are excluded).
      The switch frame is source frame 89 (30 fps); the "window" is the last 0.5 s before it on a 24 fps clock.
  R = the 19 round-28 items (runs/r28/inputs), scene lines hand-written as in round 30.
Steps (each cached in runs/r31/pred/<step>.json):
  scene   H only: Qwen3.5-27B writes the scene line from the 6 window frames (objects + current motion, no prediction).
  hind    H only: hindsight caption, Qwen3.5-27B sees the 6 window frames + 8 frames of the real next 3.5 s and says what
          happened (reference after my check; also tests hindsight captions as fine-tune targets).
  A0      round-30 prompt, 6 frames (window 0 2 4 6 8 11), thinking off, Qwen3.5-27B.
  A1      = A0 with thinking on.
  A2      = A0 with all 12 window frames.
  A3      = A0 with a structured prompt (objects, motion, contacts / support, then "Prediction:").
  A4      = A0 with Qwen3-VL-32B-Instruct.
  A5      = A0 with 12 frames spread over the 3 s before the switch (H only: the long prefix an editor also has).
Usage: python r31_predict.py qwen35 | qwen3vl"""
import json
import re
import sys
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

R = Path("/path/to/project")
O = R / "runs/r31/pred"
HUB = Path("/path/to/.huggingface/hub")
M35 = next((HUB / "models--Qwen--Qwen3.5-27B/snapshots").iterdir())
MVL = HUB / "models--Qwen--Qwen3-VL-32B-Instruct/snapshots"  # resolved when A4 runs
R_SCEN = {"0002", "0008", "0011", "0014", "0026", "0029", "0035", "0056", "0059", "0149", "0161", "0182"}
SW = 89  # switch frame (source, 30 fps)
KS6 = (0, 2, 4, 6, 8, 11)
Q = ("You see {n} frames, in time order, from {span} of a video filmed by a fixed camera. Scene: {scene}\n"
     "Predict what will physically happen in the next 3.5 seconds. Write 1-2 plain sentences describing only the events: "
     "which objects move, where they go, what they hit, whether anything falls, tips over, bounces or stops, and where things "
     "end up. Use the object names from the scene. Do not describe the camera, the lighting or the image.")
Q3 = ("You see {n} frames, in time order, from {span} of a video filmed by a fixed camera. Scene: {scene}\n"
      "Reason step by step in short lines: (1) list every object and whether it is moving (direction, speed) or still; "
      "(2) say what supports each object and whether any support is being removed; (3) say which objects will touch, hit or "
      "push which others, and in what order. Then write 'Prediction:' followed by 1-2 plain sentences describing only what "
      "will physically happen in the next 3.5 seconds: which objects move, where they go, what they hit, whether anything "
      "falls, tips over, bounces or stops, and where things end up.")
QS = ("You see 6 frames, in time order, from 0.5 seconds of a video filmed by a fixed camera. Write ONE sentence that starts "
      "with 'A fixed camera films' and names the setting and every visible object with its position, and says which objects "
      "are moving right now in these frames. Do not guess what will happen next.")
QH = ("The first 6 images are frames from 0.5 seconds of a video filmed by a fixed camera; the next 8 images are frames from "
      "the following 3.5 seconds of the same video. Scene: {scene}\nDescribe in 1-2 plain sentences what physically happens "
      "during those following 3.5 seconds: which objects move, where they go, what they hit, whether anything falls, tips "
      "over, bounces, breaks, changes or stops, and where things end up. If nothing changes, say so.")


def read(p, size=None):
    """size=(w, h) decodes scaled: the Physics-IQ files are 3840x2160 x 240 frames (~6 GB each at full size; reading all
    54 at full size was what got the job OOM-killed three times)."""
    kw = {"width": size[0], "height": size[1]} if size else {}
    with av.open(str(p)) as c:
        return [f.to_ndarray(format="rgb24", **kw) for f in c.decode(video=0)]


def im(a):
    return Image.fromarray(a).resize((640, 360), Image.BICUBIC)


def h_items():
    out = []
    for f in sorted((R / "data/piq_full/videos").glob("*.mp4")):
        sid = f.name[:4]
        if sid in R_SCEN:
            continue
        name = "H_" + sid + "_" + f.stem.split("trimmed-")[-1]
        out.append((name, f))
    return out


def win_idx(k):  # window frame k (24 fps, 0..11, frame 11 = switch) -> source frame
    return int(round(SW - (11 - k) * 1.25))


class VLM:
    def __init__(self, which):
        from transformers import AutoProcessor
        if which == "qwen35":
            from transformers import Qwen3_5ForConditionalGeneration as C
            path = M35
        else:
            from transformers import Qwen3VLForConditionalGeneration as C
            path = next(MVL.iterdir())
        self.which = which
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = C.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()

    def ask(self, ims, text, think=False, max_new=200):
        msgs = [{"role": "user", "content": [{"type": "image", "image": i} for i in ims] + [{"type": "text", "text": text}]}]
        kw = {"enable_thinking": think} if self.which == "qwen35" else {}
        inp = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                            return_tensors="pt", **kw).to("cuda")
        with torch.no_grad():
            g = self.model.generate(**inp, max_new_tokens=(4000 if think else max_new), do_sample=False)
        t = self.proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        t = t.split("</think>")[-1] if "</think>" in t else re.sub(r"<think>.*", "", t, flags=re.S)
        return t.strip()


def cache(step):
    p = O / f"{step}.json"
    return p, (json.load(open(p)) if p.exists() else {})


def run(step, items, fn):
    p, d = cache(step)
    for name, *rest in items:
        if name in d:
            continue
        d[name] = fn(name, *rest)
        json.dump(d, open(p, "w"), indent=1)
        print(step, name, "|", d[name].replace("\n", " ")[:300], flush=True)
    return d


def main():
    mode = sys.argv[1]  # qwen35 (all) | qwen35_nothink (all but A1) | qwen35_think (A1 only, own GPU) | qwen3vl
    which = "qwen3vl" if mode == "qwen3vl" else "qwen35"
    O.mkdir(parents=True, exist_ok=True)
    vlm = VLM(which)
    H = [(n, read(f, (640, 360))) for n, f in h_items()]
    Rset = []
    for d in sorted((R / "runs/r28/inputs").iterdir()):
        if d.name[:2] in ("A_", "B_"):
            Rset.append((d.name, read(d / ("src.mp4" if d.name.startswith("A_") else "none.mp4")), (d / "prompt.txt").read_text().strip()))
    hw = {n: [v[win_idx(k)] for k in range(12)] for n, v in H}
    if which == "qwen35":
        scene = run("scene", H, lambda n, v: vlm.ask([im(hw[n][k]) for k in KS6], QS))
        fut = lambda v: [v[min(len(v) - 1, SW + int(round(j * 105 / 7)))] for j in range(8)]  # noqa: E731
        run("hind", H, lambda n, v: vlm.ask([im(hw[n][k]) for k in KS6] + [im(x) for x in fut(v)], QH.format(scene=scene[n]), max_new=220))
        Hs = [(n, hw[n], scene[n]) for n, _ in H]
        Rs = [(n, v[:12], s) for n, v, s in Rset]
        q6 = lambda s: Q.format(n=6, span="the first 0.5 seconds", scene=s)  # noqa: E731
        if len(sys.argv) > 2:  # explicit steps (+ optional shard k/n -> <step>.s<k>.json, merged later) for parallel workers
            long = {n: [v[int(round(SW * k / 11))] for k in range(12)] for n, v in H}
            F = {"A0": lambda n, w, s: vlm.ask([im(w[k]) for k in KS6], q6(s)),
                 "A2": lambda n, w, s: vlm.ask([im(x) for x in w], Q.format(n=12, span="the first 0.5 seconds", scene=s)),
                 "A3": lambda n, w, s: vlm.ask([im(w[k]) for k in KS6], Q3.format(n=6, span="the first 0.5 seconds", scene=s), max_new=700),
                 "A1": lambda n, w, s: vlm.ask([im(w[k]) for k in KS6], q6(s), think=True),
                 "A5": lambda n, w, s: vlm.ask([im(x) for x in long[n]], Q.format(n=12, span="the first 3 seconds", scene=s))}
            k, m = map(int, sys.argv[3].split("/")) if len(sys.argv) > 3 else (0, 1)
            for step in sys.argv[2].split(","):
                set_ = Hs if step.endswith("_H") else Rs
                set_ = [x for i, x in enumerate(set_) if i % m == k]
                if m > 1:  # skip items already in the merged file
                    _, done = cache(step)
                    set_ = [x for x in set_ if x[0] not in done]
                run(step if m == 1 else f"{step}.s{k}", set_, F[step[:2]])
            return
        for set_, tag in ((Rs, "R"), (Hs, "H")) if mode == "qwen35_think" else ((Hs, "H"), (Rs, "R")):
            if mode != "qwen35_think":
                run(f"A0_{tag}", set_, lambda n, w, s: vlm.ask([im(w[k]) for k in KS6], q6(s)))
                run(f"A2_{tag}", set_, lambda n, w, s: vlm.ask([im(x) for x in w], Q.format(n=12, span="the first 0.5 seconds", scene=s)))
                run(f"A3_{tag}", set_, lambda n, w, s: vlm.ask([im(w[k]) for k in KS6], Q3.format(n=6, span="the first 0.5 seconds", scene=s), max_new=700))
            if mode != "qwen35_nothink":
                run(f"A1_{tag}", set_, lambda n, w, s: vlm.ask([im(w[k]) for k in KS6], q6(s), think=True))
        if mode != "qwen35_think":
            long = {n: [v[int(round(SW * k / 11))] for k in range(12)] for n, v in H}
            run("A5_H", Hs, lambda n, w, s: vlm.ask([im(x) for x in long[n]], Q.format(n=12, span="the first 3 seconds", scene=s)))
    else:
        _, scene = cache("scene")
        Hs = [(n, hw[n], scene[n]) for n, _ in H]
        Rs = [(n, v[:12], s) for n, v, s in Rset]
        for set_, tag in ((Hs, "H"), (Rs, "R")):
            run(f"A4_{tag}", set_, lambda n, w, s: vlm.ask([im(w[k]) for k in KS6], Q.format(n=6, span="the first 0.5 seconds", scene=s)))


if __name__ == "__main__":
    main()
