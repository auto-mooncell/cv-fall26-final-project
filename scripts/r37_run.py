"""Round 37: interventions with the "state is given" pipeline.
  edit  (venv with diffusers QwenImage21Pipeline): Qwen-Image-2.1 edits the switch frame (pinned frame 11 of src.mp4,
        upscaled to 1280x720, region drawn in red), the edited region (feathered mask, 1.3x the box) is pasted back, and the
        delta (edited - original) is added to all 96 frames -> runs/r37/edit/<E>/none.mp4, f11_edit.png, check sheet.
  pred  (venv cosmos25): Qwen3.5-27B, T1 style: pinned frames 0 2 4 6 8 11 of none.mp4 + the edited state line ->
        runs/r37/pred.json
  inputs (no GPU): runs/r37/inputs_S/<E> (prompt = state line) and inputs_SP/<E> (state line + prediction), round-28 format.
Usage: python r37_run.py frames|edit|write|pred|inputs (frames/write/pred/inputs: venv cosmos25; edit: venv artref312)"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
O = R / "runs/r37"
QI = "/path/to/artref/models/Qwen/Qwen-Image-2.1"
E = {
 "E1": ("0050", [470, 175, 530, 285], "Add one standing black domino, the same size and shape as the other dominoes, inside the red rectangle, so the row is evenly spaced with no gap.",
        "A fixed camera films a wooden table with a row of eight standing dominoes (black and white), evenly spaced with no gap, and a black turntable on the right with a wooden stick attached; the turntable is turning and swinging the stick toward the right end of the row."),
 "E2": ("0125", [180, 400, 620, 520], "Add a large, thick white pillow lying flat on the floor inside the red rectangle.",
        "A fixed camera films a white wall with a blue strap hanging from above, a grey brick on a wooden floor below, and a large thick white pillow lying on the floor under the strap; a yellow ceramic mug has just come off the strap and is falling toward the pillow."),
 "E3": ("0023", [740, 330, 900, 470], "Add a closed brown cardboard box standing on the coffee table inside the red rectangle.",
        "A fixed camera films a living room with a yellow sofa and a light coffee table; a black cylinder sits at the left end of the table, a closed cardboard box stands at the right end of the table, and a white ball is rolling from left to right across the table toward the box."),
 "E4": ("0017", [330, 270, 680, 450], "Remove the green sand pile inside the red rectangle and show the bare wooden table there.",
        "A fixed camera films a bare wooden table; a blue gripper above it has just let go of a blue tennis ball, which is falling toward the table."),
 "E5": ("0020", [520, 20, 960, 300], "Remove the cardboard ramp and the blue block inside the red rectangle and show the empty table and background there.",
        "A fixed camera films a light wooden table with a black cylinder on the left; a yellow tennis ball is rolling from left to right across the empty table."),
 "E6": ("0173", [415, 275, 470, 415], "Remove the red block inside the red rectangle and show the wooden table and the wall behind it there.",
        "A fixed camera films a wooden table with a broken arch: a yellow block standing on the right with a blue block lying across its top whose left end has nothing under it, and a pink block standing upright on the blue block, held at its top by a black-and-blue gripper."),
 "E7": ("0152", [720, 0, 960, 400], "Remove the dark green box inside the red rectangle and show the empty table and background there.",
        "A fixed camera films a light wooden table with a black cylinder on the left; a brown ball is rolling from left to right across the empty table."),
 "E8": ("0179", [550, 205, 650, 300], "Add a solid wooden block standing on the table inside the red rectangle.",
        "A fixed camera films a light wooden table in front of a yellow couch with black cylinders at both ends and a solid wooden block standing on the front of the table; a brown ball is rolling from right to left along the back of the table and a grey ball is rolling from left to right along the front, toward the wooden block."),
}
KEEP = " Remove the red rectangle. Keep everything else in the image exactly unchanged."


def read(p):
    import av
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def mask(box, scale=1.3, feather=6, W=960, H=544):
    x0, y0, x1, y1 = box
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * scale, (y1 - y0) * scale
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], fill=255)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(feather)), dtype=np.float32)[..., None] / 255.0


def edit(seed=42):
    import torch
    from diffusers import QwenImage21Pipeline
    pipe = QwenImage21Pipeline.from_pretrained(QI, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    tiles = []
    for e, (s, box, ptxt, _) in E.items():
        d = O / "edit" / e
        d.mkdir(parents=True, exist_ok=True)
        src = np.load(O / "edit" / e / "src.npy")
        f11 = Image.fromarray(src[11])
        big = f11.resize((1280, 720), Image.LANCZOS)
        ann = big.copy()
        k = 1280 / 960
        ImageDraw.Draw(ann).rectangle([box[0] * k, box[1] * k, box[2] * k, box[3] * k], outline=(255, 0, 0), width=4)
        out = pipe(prompt=ptxt + KEEP, image=ann, num_inference_steps=40,
                   generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        out.save(d / "edit_raw.png")
        ed = np.asarray(out.convert("RGB").resize((960, 544), Image.LANCZOS), dtype=np.float32)
        m = mask(box)
        delta = m * (ed - src[11].astype(np.float32))
        none = (src.astype(np.float32) + delta[None]).round().clip(0, 255).astype(np.uint8)
        np.save(d / "none.npy", none)
        Image.fromarray(none[11]).save(d / "f11_edit.png")
        tiles.append(np.concatenate([src[11], none[11], none[0]], 1))
        print("edit", e, flush=True)
    Image.fromarray(np.concatenate(tiles, 0)).resize((1440, 8 * 272)).save(O / "edit_check.jpg", quality=85)
    print("edit done")


def frames():  # venv with av: src.mp4 -> src.npy for the edit step
    for e in E:
        d = O / "edit" / e
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "src.npy", read(O / "src" / e / "src.mp4"))
    print("frames done")


def write():  # venv with av: none.npy -> none.mp4
    sys.path.insert(0, str(R / "scripts"))
    import r36_inputs as I
    for e in E:
        d = O / "edit" / e
        I.write(d / "none.mp4", np.load(d / "none.npy"))
    print("write done")


def pred():
    sys.path.insert(0, str(R / "scripts"))
    import r31_predict as P
    vlm = P.VLM("qwen35")
    out = json.load(open(O / "pred.json")) if (O / "pred.json").exists() else {}
    for e, (_, _, _, state) in E.items():
        if e in out:
            continue
        v = read(O / "edit" / e / "none.mp4")
        ims = [Image.fromarray(v[j]).resize((640, 360), Image.BICUBIC) for j in (0, 2, 4, 6, 8, 11)]
        out[e] = vlm.ask(ims, P.Q.format(n=6, span="the first 0.5 seconds", scene=state))
        json.dump(out, open(O / "pred.json", "w"), indent=1)
        print(e, "|", out[e], flush=True)
    print("pred done")


def inputs():
    pr = json.load(open(O / "pred.json"))
    for arm in ("S", "SP"):
        for e, (s, _, _, state) in E.items():
            d = O / f"inputs_{arm}" / e
            d.mkdir(parents=True, exist_ok=True)
            for f, src in (("none.mp4", O / "edit" / e / "none.mp4"), ("src.mp4", O / "src" / e / "src.mp4")):
                if not (d / f).exists():
                    os.symlink(src.resolve(), d / f)
            (d / "prompt.txt").write_text(state + (" " + pr[e].split("Prediction:")[-1].strip() if arm == "SP" else ""))
            json.dump({"pair": e, "t_e": 8, "frames": 96, "arm": f"r37 {arm}", "src_item": s}, open(d / "meta.json", "w"))
    print("inputs done")


if __name__ == "__main__":
    {"frames": frames, "edit": edit, "write": write, "pred": pred, "inputs": inputs}[sys.argv[1]]()
