"""Round 41: an abduction step in the predictor (PF2) vs PFn, text only, on 20 seen certain items (+3 ambiguous) and 3
fresh home items (W8, W10, W11).
  frames (cosmos25): fresh items' windows -> src.npy      edit (artref312): Qwen edit of pinned frame 11, pasted (r40 fix)
  write  (cosmos25): none.mp4 + check sheet              pred (cosmos25): PFn (fresh only) and PF2 (all) -> runs/r41/pred.json
  blind  (no GPU):   PFn / PF2 texts shuffled per item -> runs/r41/blind.txt, key runs/r41/blind_key.json
Usage: python r41_run.py frames|edit|write|pred|blind"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r41"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402
import r38_run as R38  # noqa: E402
import r40_run as R40  # noqa: E402

FRESH = {
 "W8": ("pt_video_8054_0", [585, 345, 775, 460],
        "Remove the red book inside the red rectangle and show the empty dark red table there.",
        "A fixed camera films a dark red table with a pen at the back left, an orange and a small cup at the back right and a person in a dark jacket standing behind it; a clear plastic bottle lying on its side is rolling from left to right across the table.",
        "removed the book",
        "The plastic bottle keeps rolling to the right across the table, past the middle of the table, and slowly comes to rest further right."),
 "W10": ("pt_video_6293_1", [640, 215, 725, 315],
         "Add a thick hardcover book standing upright on the wooden table inside the red rectangle.",
         "A fixed camera films a wooden table with a person standing behind it, a metal jug with a long thin spout at the front right and a thick book standing upright on the table; a small orange ping-pong ball is rolling fast from left to right toward the book.",
         "added a thick book standing upright",
         "The ping-pong ball hits the standing book and bounces back to the left; the book stays standing."),
 "W11": ("pt_video_8054_0", [120, 335, 200, 385],
         "Remove the pen inside the red rectangle and show the empty dark red table there.",
         "A fixed camera films a dark red table with a red book lying on the right, an orange and a small cup at the back right and a person in a dark jacket standing behind it; a clear plastic bottle lying on its side is rolling from left to right toward the book.",
         "removed the pen",
         "The plastic bottle rolls to the right into the book and stops against it."),
}
QPF2 = ("The first 6 images are frames, in time order, from the first 0.5 seconds of an edited video filmed by a fixed camera. "
        "Scene (after the edit): {scene}\nThe user changed the video at this moment: {edit}.\nThe next 8 images show what "
        "happened in the ORIGINAL video, without the edit, during the following 3.5 seconds.\n"
        "Answer in three short steps.\n"
        "Step 1 (original): which objects moved in the original video, and did any moving object touch, hit or get stopped "
        "by the object the user removed, or pass the place where the user added something?\n"
        "Step 2 (what changes): a moving object that was stopped, slowed or turned back by a removed object now keeps moving "
        "the way it was moving; for a moving object that will reach an added object, compare their sizes and weights to "
        "decide whether the moving object stops or bounces back and whether the added object moves; everything the edit "
        "does not touch happens as in the original.\n"
        "Step 3: write 'Prediction:' followed by 1-2 plain sentences describing only what physically happens in the EDITED "
        "video in the next 3.5 seconds: which objects move, where they go, what they hit, whether anything falls, tips "
        "over, bounces or stops, and where things end up. Do not mention the edit, the original video, or objects that are "
        "no longer in the scene.")


def items():
    """name -> (edited none.mp4, src.mp4, state line, neutral edit words, certain?)"""
    out = {}
    for n, (ed, src, state, _) in R38.items().items():
        if n in R38.DROP:
            continue
        out[n] = (ed, src, state, R38.EWN[n], n not in ("E3", "E8", "N7"))
    for w, (clip, _, _, state, words, _) in R40.W.items():
        out[w] = (R40.O / "edit" / w / "none.mp4", R40.O / "src" / clip / "src.mp4", state, words, True)
    for w, (clip, _, _, state, words, _) in FRESH.items():
        out[w] = (O / "edit" / w / "none.mp4", O / "src" / clip / "src.mp4", state, words, True)
    return out


def frames():
    for w, (clip, *_r) in FRESH.items():
        d = O / "edit" / w
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "src.npy", R37.read(O / "src" / clip / "src.mp4"))
    print("frames done")


def edit(seed=42):
    import torch
    from diffusers import QwenImage21Pipeline
    pipe = QwenImage21Pipeline.from_pretrained(R37.QI, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for w, (clip, box, ptxt, *_r) in FRESH.items():
        d = O / "edit" / w
        if (d / "none.npy").exists():
            continue
        v = np.load(d / "src.npy")
        big = Image.fromarray(v[11]).resize((1280, 720), Image.LANCZOS)
        k = 1280 / 960
        ImageDraw.Draw(big).rectangle([box[0] * k, box[1] * k, box[2] * k, box[3] * k], outline=(255, 0, 0), width=4)
        out = pipe(prompt=ptxt + R37.KEEP, image=big, num_inference_steps=40,
                   generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        out.save(d / "edit_raw.png")
        ed = np.asarray(out.convert("RGB").resize((960, 544), Image.LANCZOS), dtype=np.float32)
        m = R37.mask(box)  # paste, not delta (round-40 amendment)
        np.save(d / "none.npy", (m[None] * ed[None] + (1 - m[None]) * v.astype(np.float32)).round().clip(0, 255).astype(np.uint8))
        print("edit", w, flush=True)
    print("edit done")


def write():
    import r36_inputs as I
    tiles = []
    for w in FRESH:
        d = O / "edit" / w
        none, s = np.load(d / "none.npy"), np.load(d / "src.npy")
        I.write(d / "none.mp4", none)
        t = Image.fromarray(np.concatenate([s[11], none[11], none[0]], 1)).resize((1440, 272))
        ImageDraw.Draw(t).text((4, 4), w, fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    Image.fromarray(np.concatenate(tiles, 0)).save(O / "edit_check.jpg", quality=85)
    print("write done")


def pred():
    import r31_predict as P
    vlm = P.VLM("qwen35")
    f = O / "pred.json"
    out = json.load(open(f)) if f.exists() else {}
    sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
    for n, (ed, src, state, words, _) in items().items():
        o = out.setdefault(n, {})
        need = ["PF2"] + (["PFn"] if n in FRESH else [])
        if all(a in o for a in need):
            continue
        v, fv = R37.read(ed), R37.read(src)
        ims = [sz(v[j]) for j in R38.WIN] + [sz(fv[min(j, len(fv) - 1)]) for j in R38.FACT]
        if "PFn" in need and "PFn" not in o:
            o["PFn"] = vlm.ask(ims, R38.QPF.format(scene=state, edit=words), max_new=250)
        if "PF2" not in o:
            o["PF2"] = vlm.ask(ims, QPF2.format(scene=state, edit=words), max_new=600)
        json.dump(out, open(f, "w"), indent=1)
        print(n, json.dumps(o)[:400], flush=True)
    print("pred done")


def blind():
    import r39b_inputs as C
    new = json.load(open(O / "pred.json"))
    old = {**json.load(open(R / "runs/r38/pred.json")), **json.load(open(R / "runs/r40/pred.json"))}
    rng = random.Random(41)
    key, lines = {}, []
    for n in items():
        texts = {"PF2": new[n]["PF2"], "PFn": new[n].get("PFn") or old[n]["PFn"]}
        arms = sorted(texts)
        rng.shuffle(arms)
        key[n] = {chr(97 + i): a for i, a in enumerate(arms)}
        lines.append(f"== {n}")
        lines += [f"  {chr(97 + i)}: {C.clean(texts[a])}" for i, a in enumerate(arms)]
    (O / "blind.txt").write_text("\n".join(lines) + "\n")
    json.dump(key, open(O / "blind_key.json", "w"), indent=1)
    print("blind done")


if __name__ == "__main__":
    {"frames": frames, "edit": edit, "write": write, "pred": pred, "blind": blind}[sys.argv[1]]()
