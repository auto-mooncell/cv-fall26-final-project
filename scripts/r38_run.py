"""Round 38: counterfactual predictor from the factual video.
  frames (venv cosmos25): runs/r38/src/<item>/src.mp4 -> runs/r38/edit/<N>/src.npy
  edit   (venv artref312): Qwen-Image-2.1 edit of the switch frame, pasted into all 96 frames (as round 37) -> none.npy
  write  (venv cosmos25): none.npy -> none.mp4, check sheet runs/r38/edit_check.jpg
  pred   (venv cosmos25): arms P0 / P0e / PF for E1-E8 (round-37 edits) and N1-N9 -> runs/r38/pred.json
         P0  = T1: 6 edited window frames (0 2 4 6 8 11) + the edited state line (round-31 prompt Q)
         P0e = P0 + "The user changed the video at this moment: <edit words>."
         PF  = P0e + 8 frames of the original (unedited) video over the next 3.5 s, introduced as what happened without the edit
  blind  (no GPU): shuffled arm texts per item -> runs/r38/blind_pred.txt, key runs/r38/blind_pred_key.json
Usage: python r38_run.py frames|edit|write|pred|blind"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r38"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402  (mask, read, KEEP, E, QI)

# N: (item, region, Qwen edit prompt, edited state line, edit words)
N = {
 "N1": ("0032", [615, 60, 725, 165], "Add a heavy black cast-iron kettlebell standing on the table inside the red rectangle.",
        "A fixed camera films a light wooden table with black cylinders at both ends and a heavy black kettlebell standing near the back of the table; a blue ball is rolling to the left and a yellow tennis ball is rolling away from the camera toward the kettlebell.",
        "added a heavy black kettlebell on the table in the yellow ball's path"),
 "N2": ("0062", [410, 175, 620, 395], "Remove the yellow rubber duck inside the red rectangle and show the empty wooden table there.",
        "A fixed camera films an empty wooden table in front of a white wall.",
        "removed the rubber duck from the table"),
 "N3": ("0113", [195, 55, 505, 365], "Remove the black balloon inside the red rectangle and show the wooden table and the white wall behind it there; keep the thin wooden stick and the burning match at its tip.",
        "A fixed camera films a wooden table with a black turntable on the right; a long thin wooden stick is attached to the turntable with a burning match at its far left tip, and the turntable is turning.",
        "removed the balloon that was next to the match"),
 "N4": ("0134", [250, 250, 700, 544], "Remove the glass bowl of water inside the red rectangle and show the empty wooden table there.",
        "A fixed camera films a wooden table in front of a white wall; an orange-and-black gripper above it has just let go of a crumpled ball of white paper, which is falling toward the bare table.",
        "removed the glass bowl of water from under the paper"),
 "N5": ("0143", [370, 290, 585, 544],  # redone (seed 7, wider box): first edit left a blue strip
        "Remove the blue water and the green band from the tall glass inside the red rectangle, so the tall glass is completely empty and clear.",
        "A fixed camera films a tall, empty clear glass standing on a wooden table; a potato has just been released at the top of the glass and is falling down inside it.",
        "removed the water from the tall glass"),
 "N6": ("0197", [565, 25, 715, 260], "Remove the black kettlebell inside the red rectangle and show the empty table and the yellow sofa behind it there.",
        "A fixed camera films a light wooden table in front of a yellow sofa, with a black cylinder on the left and a small yellow rubber duck standing on the right; a grey ball is rolling from left to right toward the duck.",
        "removed the kettlebell that stood between the ball and the duck"),
 "N7": ("0197", [565, 25, 715, 260], "Replace the black kettlebell inside the red rectangle with a small empty white paper cup standing upside down on the table.",
        "A fixed camera films a light wooden table in front of a yellow sofa, with a black cylinder on the left, a small empty white paper cup standing upside down in the middle, and a small yellow rubber duck standing on the right behind the cup; a grey ball is rolling from left to right toward the cup.",
        "replaced the kettlebell with a small empty paper cup"),
 "N8": ("0017", [330, 270, 680, 450], "Replace the green sand pile inside the red rectangle with a large, thick white pillow lying flat on the table.",
        "A fixed camera films a wooden table with a large thick white pillow lying on it; a blue gripper above has just let go of a blue tennis ball, which is falling toward the pillow.",
        "replaced the pile of sand with a thick pillow"),
 "N9": ("0173", [530, 275, 585, 415], "Remove the yellow block inside the red rectangle and show the wooden table and the wall behind it there.",
        "A fixed camera films a wooden table with a broken arch: a red block standing on the left with a blue block lying across its top whose right end has nothing under it, and a pink block standing upright on the blue block, held at its top by a black-and-blue gripper.",
        "removed the yellow block that held up the right end of the blue block"),
}
EW = {
 "E1": "added a standing black domino in the gap of the row", "E2": "put a thick white pillow on the floor under the falling mug",
 "E3": "put a closed cardboard box at the right end of the coffee table", "E4": "removed the pile of green sand from the table",
 "E5": "removed the cardboard ramp and the blue block", "E6": "removed the red block that held up the left end of the blue block",
 "E7": "removed the dark green box", "E8": "put a solid wooden block on the table in the grey ball's lane",
}
EWN = {  # round 38b: neutral edit words (what was added / removed / replaced, no causal role)
 "E1": "added a black domino", "E2": "added a white pillow on the floor", "E3": "added a cardboard box on the table",
 "E4": "removed the green sand", "E5": "removed the cardboard ramp and the blue block", "E6": "removed the red block",
 "E7": "removed the dark green box", "E8": "added a wooden block on the table", "N1": "added a black kettlebell on the table",
 "N2": "removed the rubber duck", "N4": "removed the glass bowl", "N5": "removed the water from the glass",
 "N6": "removed the kettlebell", "N7": "replaced the kettlebell with a paper cup", "N8": "replaced the sand with a pillow",
 "N9": "removed the yellow block",
}
DROP = {"N3"}  # edit check: balloon ghost in pinned frames 0-8 (it moves before the switch frame) -> dropped
WIN = (0, 2, 4, 6, 8, 11)
FACT = (20, 32, 44, 56, 68, 80, 90, 95)
TAIL = ("Write 1-2 plain sentences describing only the events: which objects move, where they go, what they hit, whether "
        "anything falls, tips over, bounces or stops, and where things end up. Use the object names from the scene. Do not "
        "describe the camera, the lighting or the image.")
QPF = ("The first 6 images are frames, in time order, from the first 0.5 seconds of an edited video filmed by a fixed camera. "
       "Scene (after the edit): {scene}\nThe user changed the video at this moment: {edit}.\nThe next 8 images show what "
       "happened in the ORIGINAL video, without the edit, during the following 3.5 seconds. Use them to see how things were "
       "moving and how fast. Predict what will physically happen in the EDITED video in the next 3.5 seconds instead: keep "
       "what the edit does not affect as in the original, and change what the edit changes. " + TAIL)


def items():
    """name -> (edited none.mp4, src.mp4, state line, edit words)"""
    out = {}
    for e, (_, _, _, state) in R37.E.items():
        out[e] = (R / "runs/r37/edit" / e / "none.mp4", R / "runs/r37/src" / e / "src.mp4", state, EW[e])
    for n, (s, _, _, state, w) in N.items():
        out[n] = (O / "edit" / n / "none.mp4", O / "src" / s / "src.mp4", state, w)
    return out


def frames():
    for n, (s, *_) in N.items():
        d = O / "edit" / n
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "src.npy", R37.read(O / "src" / s / "src.mp4"))
    print("frames done")


def edit(seed=42):
    import torch
    from diffusers import QwenImage21Pipeline
    pipe = QwenImage21Pipeline.from_pretrained(R37.QI, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for n, (s, box, ptxt, _, _) in N.items():
        d = O / "edit" / n
        if (d / "none.npy").exists():
            continue
        src = np.load(d / "src.npy")
        big = Image.fromarray(src[11]).resize((1280, 720), Image.LANCZOS)
        k = 1280 / 960
        ImageDraw.Draw(big).rectangle([box[0] * k, box[1] * k, box[2] * k, box[3] * k], outline=(255, 0, 0), width=4)
        out = pipe(prompt=ptxt + R37.KEEP, image=big, num_inference_steps=40,
                   generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        out.save(d / "edit_raw.png")
        ed = np.asarray(out.convert("RGB").resize((960, 544), Image.LANCZOS), dtype=np.float32)
        delta = R37.mask(box) * (ed - src[11].astype(np.float32))
        np.save(d / "none.npy", (src.astype(np.float32) + delta[None]).round().clip(0, 255).astype(np.uint8))
        print("edit", n, flush=True)
    print("edit done")


def write():
    import r36_inputs as I
    tiles = []
    for n in N:
        d = O / "edit" / n
        none, src = np.load(d / "none.npy"), np.load(d / "src.npy")
        I.write(d / "none.mp4", none)
        t = Image.fromarray(np.concatenate([src[11], none[11], none[0]], 1)).resize((1440, 272))
        ImageDraw.Draw(t).text((4, 4), n, fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    Image.fromarray(np.concatenate(tiles, 0)).save(O / "edit_check.jpg", quality=85)
    print("write done")


def pred():
    import r31_predict as P
    vlm = P.VLM("qwen35")
    f = O / "pred.json"
    out = json.load(open(f)) if f.exists() else {}
    sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
    for n, (ed, src, state, w) in items().items():
        o = out.setdefault(n, {})
        v = R37.read(ed)
        win = [sz(v[j]) for j in WIN]
        q0 = P.Q.format(n=6, span="the first 0.5 seconds", scene=state)
        if "P0" not in o:
            o["P0"] = vlm.ask(win, q0)
        if "P0e" not in o:
            o["P0e"] = vlm.ask(win, q0.replace("\nPredict", f"\nThe user changed the video at this moment: {w}.\nPredict"))
        if "PF" not in o:
            fv = R37.read(src)
            o["PF"] = vlm.ask(win + [sz(fv[min(j, len(fv) - 1)]) for j in FACT], QPF.format(scene=state, edit=w), max_new=250)
        json.dump(out, open(f, "w"), indent=1)
        print(n, json.dumps(o), flush=True)
    print("pred done")


def predn():  # round 38b: P0e / PF with neutral edit words -> arms P0en, PFn in pred.json
    import r31_predict as P
    vlm = P.VLM("qwen35")
    f = O / "pred.json"
    out = json.load(open(f))
    sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
    for n, (ed, src, state, _) in items().items():
        if n in DROP:
            continue
        o, w = out.setdefault(n, {}), EWN[n]
        v = R37.read(ed)
        win = [sz(v[j]) for j in WIN]
        q0 = P.Q.format(n=6, span="the first 0.5 seconds", scene=state)
        if "P0en" not in o:
            o["P0en"] = vlm.ask(win, q0.replace("\nPredict", f"\nThe user changed the video at this moment: {w}.\nPredict"))
        if "PFn" not in o:
            fv = R37.read(src)
            o["PFn"] = vlm.ask(win + [sz(fv[min(j, len(fv) - 1)]) for j in FACT], QPF.format(scene=state, edit=w), max_new=250)
        json.dump(out, open(f, "w"), indent=1)
        print(n, json.dumps({k: o[k] for k in ("P0en", "PFn")}), flush=True)
    print("predn done")


def blind(arms_only=None, tag="", seed=38):
    pr = json.load(open(O / "pred.json"))
    if arms_only:
        pr = {n: {a: t for a, t in v.items() if a in arms_only} for n, v in pr.items()}
    rng = random.Random(seed)
    key, lines = {}, []
    for n in sorted(k for k in pr if k not in DROP):
        arms = sorted(pr[n])
        rng.shuffle(arms)
        key[n] = {chr(97 + i): a for i, a in enumerate(arms)}
        lines.append(f"== {n}")
        lines += [f"  {chr(97 + i)}: {pr[n][a].split('Prediction:')[-1].strip()}" for i, a in enumerate(arms)]
    (O / f"blind_pred{tag}.txt").write_text("\n".join(lines) + "\n")
    json.dump(key, open(O / f"blind_pred_key{tag}.json", "w"), indent=1)
    print("blind done")


if __name__ == "__main__":
    if sys.argv[1] == "blindn":  # round 38b sheet: only the neutral-word arms
        blind({"P0en", "PFn"}, "_n", 381)
        sys.exit()
    f = {"frames": frames, "edit": edit, "write": write, "pred": pred, "predn": predn, "blind": blind}[sys.argv[1]]
    f(int(sys.argv[2])) if len(sys.argv) > 2 else f()
