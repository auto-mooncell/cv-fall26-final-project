"""Round 30 end frames (venv cosmos25: av + diffusers 0.42 dev with Qwen-Image-2.1).
end_pred/<pair>.png: Qwen-Image-2.1 edits the last pinned frame (window frame 11, 1280 x 720) into "the same scene 3.5 s
later, after <VLM prediction>"; end_real/<pair>.png: the real last window frame (unedited items only).
Items = the 7 round-29 failures. Also runs/r30/end_check.jpg (frame 11 | predicted end | real end)."""
import json
import sys
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

R = Path("/path/to/project")
O = R / "runs/r30"
QI = "/path/to/artref/models/Qwen/Qwen-Image-2.1"
ITEMS = ["A_ball_train", "A_ball_block_fall", "A_duck_box_fall", "A_stack_release", "A_duck_hit", "B_cup_duck", "B_cup_train"]
EDIT = ("Show this exact same scene about 3.5 seconds later, after the following has happened: {pred} "
        "Keep the camera viewpoint, the lighting, the background and every object that did not move exactly the same.")


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def main():
    pred = json.load(open(O / "pred.json"))
    (O / "end_pred").mkdir(exist_ok=True)
    (O / "end_real").mkdir(exist_ok=True)
    from diffusers import QwenImage21Pipeline
    pipe = QwenImage21Pipeline.from_pretrained(QI, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    rows = []
    for p in ITEMS:
        d = R / "runs/r28/inputs" / p
        v = read(d / ("src.mp4" if p.startswith("A_") else "none.mp4"))
        f11 = Image.fromarray(v[11]).resize((1280, 720), Image.BICUBIC)
        out = pipe(prompt=EDIT.format(pred=pred[p]), image=f11, num_inference_steps=40,
                   generator=torch.Generator("cuda").manual_seed(42)).images[0].convert("RGB").resize((1280, 720), Image.LANCZOS)
        out.save(O / "end_pred" / f"{p}.png")
        cells = [f11, out]
        if p.startswith("A_"):
            real = Image.fromarray(v[-1]).resize((1280, 720), Image.BICUBIC)
            real.save(O / "end_real" / f"{p}.png")
            cells.append(real)
        rows.append(np.concatenate([np.asarray(c.resize((480, 270))) for c in cells] + [np.zeros((270, 480 * (3 - len(cells)), 3), np.uint8)], 1))
        print(p, flush=True)
    Image.fromarray(np.concatenate(rows, 0)).save(O / "end_check.jpg", quality=85)


if __name__ == "__main__":
    main()
