"""Round 44: the round-41b pipeline on fixed-camera lab clips from PisaBench real / Morpheus real / IRIS (windows from
r44_frames.py, pre-registration in RESEARCH.md round 44).
  frames (cosmos25):  src.mp4 -> src.npy for the edit step
  edit   (artref312): Qwen-Image-2.1 edit of pinned frame 11 (seed per item, default 42), pasted with the feathered 1.3x mask
                      into all 96 frames (round-40 amendment)
  write  (cosmos25):  none.npy -> none.mp4, check sheet runs/r44/edit_check.jpg (the insert gate is read on this sheet)
  pred   (cosmos25):  PF2 text (Qwen3.5-27B, as round 41) -> runs/r44/pred.json
  inputs (no GPU):    runs/r44/inputs_{S,PF2,O}/<item> in the round-28 format
  repaste (no GPU):   none.npy again from edit_raw.png with mask_for() (items from argv)
Usage: python r44_run.py frames|edit|repaste ITEM..|write|pred|inputs"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r44"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402  (mask, read, KEEP, QI)
import r38_run as R38  # noqa: E402  (WIN, FACT)

# item: (kind, region 960x544, Qwen edit prompt, edited state line, neutral edit words, expected outcome (O arm))
ITEMS = {
 "P1": ("null", [70, 340, 225, 544],
        "Remove the white plastic rack inside the red rectangle and show the green artificial grass there.",
        "A fixed camera films green artificial turf with a white bottle with a yellow cap, a small white box, a water bottle and a white-and-green book leaning upright on a dark book; a black tumbler is falling from above toward the water bottle and the leaning book.",
        "removed the white rack at the far left",
        "The black tumbler lands between the water bottle and the leaning book, then tips over and rolls forward onto the grass in front of the book; the white bottle and the book stay where they are."),
 "P2": ("removal", [540, 255, 750, 535],
        "Remove the two books standing upright inside the red rectangle and show the green artificial grass there.",
        "A fixed camera films green artificial turf with a white rack, a white bottle with a yellow cap, a water bottle and a light-blue round tin lying on the grass; a white-and-pink phone box is falling from above toward the empty grass to the right of the tin.",
        "removed the books standing on the right",
        "The phone box falls onto the empty grass to the right of the blue tin, bounces once and lies flat; nothing else moves."),
 "P3": ("insert", [225, 220, 400, 345],
        "Add a closed brown cardboard box standing on the wooden floor inside the red rectangle, directly below the falling black picture frame. The box is about as wide as the rectangle and casts a soft shadow on the floor.",
        "A camera looks down at a wooden floor with an orange can holding a paper cup, a green-and-white box, a green tissue box, a blue bottle, a water bottle and a closed brown cardboard box; a black picture frame is falling from above toward the cardboard box.",
        "put a cardboard box on the floor below the falling picture frame",
        "The black picture frame drops onto the top of the cardboard box and stays on it instead of reaching the floor; the other objects do not move."),
 "P4": ("removal", [585, 265, 765, 500],
        "Remove the brown book standing upright inside the red rectangle and show the green artificial grass there.",
        "A fixed camera films green artificial turf with a white rack, a white bottle with a yellow cap, a water bottle and a flat white tray on the grass; a light-blue round tin is falling from above toward the empty grass at the right.",
        "removed the book standing on the right",
        "The round tin falls onto the empty grass at the right, bounces a little and lies flat there; the bottles, the rack and the tray stay still."),
 "M1": ("insert", [555, 225, 645, 312],
        "Add a solid wooden block standing on the sloping wooden ramp inside the red rectangle, its bottom resting on the ramp surface.",
        "A fixed camera films a light wooden ramp sloping down to the right in front of a white wall, with a wooden block standing on the ramp; an orange is rolling down the ramp toward the block.",
        "put a wooden block on the ramp",
        "The orange rolls down the ramp, hits the wooden block and stops against it, bouncing back a little; the block stays in place."),
 "M2": ("insert", [640, 160, 720, 240],
        "Add a solid wooden block standing on the thin sloping board inside the red rectangle, its bottom resting on the board.",
        "A fixed camera films a thin wooden board sloping down to the right in front of a white wall, with a wooden block standing on the board; a grey hardcover book is sliding down the board toward the block.",
        "put a wooden block on the sloping board",
        "The book slides down the board into the wooden block and stops against it; the block stays in place."),
 "M3": ("null", [120, 400, 230, 490],
        "Add a white coffee mug standing on the floor inside the red rectangle.",
        "A fixed camera films a light wooden ramp sloping down to the right in front of a white wall, with a white coffee mug on the floor below the ramp; a red soda can is rolling down the ramp to the right.",
        "put a coffee mug on the floor under the ramp",
        "The red can keeps rolling down the ramp to the right and reaches the lower right end of the ramp; the mug stays where it is."),
 "I1": ("removal", [640, 190, 880, 480],
        "Remove the pyramid of red and blue plastic cones inside the red rectangle and show the empty carpet and the white wall there.",
        "A fixed camera films an empty carpeted room with a white wall and a window; a kicked orange-and-black football is rolling slowly to the right across the carpet.",
        "removed the pyramid of cones on the right",
        "The football keeps rolling slowly to the right across the empty carpet, slows down and stops or rolls out of view on the right; nothing else moves."),
 "I2": ("insert", [525, 235, 605, 350],
        "Add a heavy wooden crate standing on the carpet inside the red rectangle, between the football and the pyramid of cones.",
        "A fixed camera films a carpeted room with a pyramid of red and blue plastic cones by the white wall and a heavy wooden crate standing on the carpet in front of the pyramid; a person has just kicked an orange-and-black football, which is rolling to the right toward the crate.",
        "put a wooden crate in front of the cones",
        "The football rolls into the wooden crate, bounces back to the left and stops; the crate does not move and the pyramid of cones stays standing."),
 "I4": ("insert", [430, 262, 510, 345],
        "Add a solid wooden block standing on the sloping white board inside the red rectangle, its bottom resting on the board.",
        "A fixed camera films a white board sloping down to the left from a black table to the carpet, with a wooden block standing in the middle of the board; a hand has just let go of a red plastic cone at the top of the board.",
        "put a wooden block on the sloping board",
        "The red cone slides down the board into the wooden block and stops against it on the board (it may tip over); it does not reach the floor."),
}
SEED = {"I4": 7}  # item -> Qwen seed when the insert gate asked for a redo (recorded in RESEARCH.md)
# round-44 amendment (edit check, before any text or clip): the falling object's bottom edge at frame 11 lies inside the
# feathered paste mask, so pasting frame 11 into frames 0-10 leaves a floating sliver of it. Cut the mask above this row.
MASKTOP = {"P4": 264}
# insert gate: I4 failed twice (seed 42 low region; seed 7 on the board line: block behind the board, base fades) -> dropped
DROP = {"I4"}


def mask_for(it, box):
    m = R37.mask(box)
    if it in MASKTOP:
        t = MASKTOP[it]
        m[:t] = 0
        m[t:t + 6] *= np.linspace(0, 1, 6, dtype=m.dtype).reshape(-1, 1, 1)
    return m


def src(it):
    return O / "src" / it / "src.mp4"


def frames():
    for it in ITEMS:
        d = O / "edit" / it
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "src.npy").exists():
            np.save(d / "src.npy", R37.read(src(it)))
    print("frames done")


def edit():
    import torch
    from diffusers import QwenImage21Pipeline
    pipe = QwenImage21Pipeline.from_pretrained(R37.QI, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for it, (kind, box, ptxt, *_) in ITEMS.items():
        d = O / "edit" / it
        if (d / "none.npy").exists():
            continue
        v = np.load(d / "src.npy")
        big = Image.fromarray(v[11]).resize((1280, 720), Image.LANCZOS)
        k = 1280 / 960
        ImageDraw.Draw(big).rectangle([box[0] * k, box[1] * k, box[2] * k, box[3] * k], outline=(255, 0, 0), width=4)
        out = pipe(prompt=ptxt + R37.KEEP, image=big, num_inference_steps=40,
                   generator=torch.Generator("cuda").manual_seed(SEED.get(it, 42))).images[0]
        out.save(d / "edit_raw.png")
        ed = np.asarray(out.convert("RGB").resize((960, 544), Image.LANCZOS), dtype=np.float32)
        m = mask_for(it, box)
        np.save(d / "none.npy", (m[None] * ed[None] + (1 - m[None]) * v.astype(np.float32)).round().clip(0, 255)
                .astype(np.uint8))
        print("edit", it, kind, flush=True)
    print("edit done")


def repaste():
    """rebuild none.npy from the saved Qwen output (edit_raw.png) with mask_for(); items from argv"""
    for it in sys.argv[2:]:
        box = ITEMS[it][1]
        d = O / "edit" / it
        v = np.load(d / "src.npy").astype(np.float32)
        ed = np.asarray(Image.open(d / "edit_raw.png").convert("RGB").resize((960, 544), Image.LANCZOS), dtype=np.float32)
        m = mask_for(it, box)
        np.save(d / "none.npy", (m[None] * ed[None] + (1 - m[None]) * v).round().clip(0, 255).astype(np.uint8))
        print("repaste", it, flush=True)


def write():
    import r36_inputs as I
    tiles = []
    for it, (kind, box, *_) in ITEMS.items():
        d = O / "edit" / it
        none, s = np.load(d / "none.npy"), np.load(d / "src.npy")
        I.write(d / "none.mp4", none)
        crop = lambda a: Image.fromarray(a).crop((max(0, box[0] - 120), max(0, box[1] - 80), min(960, box[2] + 120),  # noqa: E731
                                                  min(544, box[3] + 80))).resize((480, 272))
        t = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(s[11]).resize((480, 272))),
                                            np.asarray(Image.fromarray(none[11]).resize((480, 272))),
                                            np.asarray(crop(none[11])), np.asarray(Image.fromarray(none[0]).resize((480, 272)))], 1))
        ImageDraw.Draw(t).text((4, 4), f"{it} {kind}", fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    Image.fromarray(np.concatenate(tiles, 0)).save(O / "edit_check.jpg", quality=85)
    print("write done")


def pred():
    import r31_predict as P
    import r41_run as R41
    vlm = P.VLM("qwen35")
    f = O / "pred.json"
    out = json.load(open(f)) if f.exists() else {}
    sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
    for it, (kind, _, _, state, words, _) in ITEMS.items():
        if it in out or it in DROP:
            continue
        v, fv = R37.read(O / "edit" / it / "none.mp4"), R37.read(src(it))
        ims = [sz(v[j]) for j in R38.WIN] + [sz(fv[min(j, len(fv) - 1)]) for j in R38.FACT]
        out[it] = {"PF2": vlm.ask(ims, R41.QPF2.format(scene=state, edit=words), max_new=600)}
        json.dump(out, open(f, "w"), indent=1)
        print(it, json.dumps(out[it])[:400], flush=True)
    print("pred done")


def inputs():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    for arm in ("S", "PF2", "O"):
        for it, (kind, _, _, state, _, exp) in ITEMS.items():
            if it in DROP:
                continue
            d = O / f"inputs_{arm}" / it
            d.mkdir(parents=True, exist_ok=True)
            for fn, p in (("none.mp4", O / "edit" / it / "none.mp4"), ("src.mp4", src(it))):
                if not (d / fn).exists():
                    os.symlink(p.resolve(), d / fn)
            tail = {"S": "", "PF2": " " + C.clean(pr[it]["PF2"]), "O": " " + exp}[arm]
            (d / "prompt.txt").write_text(state + tail)
            json.dump({"pair": it, "t_e": 8, "frames": 96, "arm": f"r44 {arm}", "kind": kind}, open(d / "meta.json", "w"))
    print("inputs done")


if __name__ == "__main__":
    {"frames": frames, "edit": edit, "repaste": repaste, "write": write, "pred": pred, "inputs": inputs}[sys.argv[1]]()
