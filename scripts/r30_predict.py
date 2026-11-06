"""Round 30 predictor (venv artref312: transformers 5.22): Qwen3.5-27B sees 6 of the 12 pinned frames (window frames
0 2 4 6 8 11 = the first 0.5 s, edit included) + the scene line (prompt.txt) and writes what happens in the next 3.5 s.
Sets: R = runs/r28/inputs/{A_*, B_*} (19), P = runs/r30/inputs_p/P_* (24). Greedy decoding, thinking off.
Out runs/r30/pred.json {pair: text}; also runs/r30/pred_frames/<pair>.jpg (the 6 frames it saw)."""
import json
import re
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

R = Path("/path/to/project")
O = R / "runs/r30"
MODEL = next(Path("/path/to/.huggingface/hub/models--Qwen--Qwen3.5-27B/snapshots").iterdir())
KS = (0, 2, 4, 6, 8, 11)
Q = ("You see 6 frames, in time order, from the first 0.5 seconds of a video filmed by a fixed camera. Scene: {scene}\n"
     "Predict what will physically happen in the next 3.5 seconds. Write 1-2 plain sentences describing only the events: "
     "which objects move, where they go, what they hit, whether anything falls, tips over, bounces or stops, and where things "
     "end up. Use the object names from the scene. Do not describe the camera, the lighting or the image.")


def frames(p):
    with av.open(str(p)) as c:
        v = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    return [Image.fromarray(v[k]).resize((640, 360), Image.BICUBIC) for k in KS]


def main():
    items = []
    for d in sorted((R / "runs/r28/inputs").iterdir()):
        if d.name[:2] in ("A_", "B_"):
            items.append((d.name, d / ("src.mp4" if d.name.startswith("A_") else "none.mp4"), (d / "prompt.txt").read_text().strip()))
    for d in sorted((O / "inputs_p").iterdir()):
        items.append((d.name, d / "src.mp4", (d / "prompt.txt").read_text().strip()))
    out_p = O / "pred.json"
    pred = json.load(open(out_p)) if out_p.exists() else {}
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    proc = AutoProcessor.from_pretrained(MODEL)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    (O / "pred_frames").mkdir(exist_ok=True)
    for pair, vid, scene in items:
        if pair in pred:
            continue
        ims = frames(vid)
        Image.fromarray(np.concatenate([np.asarray(i.resize((320, 180))) for i in ims], 1)).save(O / "pred_frames" / f"{pair}.jpg", quality=80)
        msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in ims] + [{"type": "text", "text": Q.format(scene=scene)}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                                       enable_thinking=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=160, do_sample=False)
        text = proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        pred[pair] = text
        json.dump(pred, open(out_p, "w"), indent=1)
        print(pair, "|", text, flush=True)


if __name__ == "__main__":
    main()
