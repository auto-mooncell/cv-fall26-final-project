"""Round 78: target resolver v2 for DELETE (no GT). Candidates = round 75's GroundingDINO boxes (runs/r75/cands).
  ordinal phrase ("the fourth domino"): candidates of the head noun sorted left to right, k-th (k from the word).
  otherwise: Qwen3-VL-32B sees the full frame with numbered boxes AND one crop per candidate (numbered, 2x the box,
  at least 160 px), and answers the number of the object the instruction names.
  pick2 (vllm env) -> runs/r78/pick2.json ; score (CPU) -> accuracy against runs/r77/oracle.json (GT identity)"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
C75 = R / "runs/r75/cands"
O = R / "runs/r78"
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}


def ordinal(ph):
    for w, k in ORD.items():
        if re.search(rf"\b{w}\b", ph, re.I):
            return k
    return None


def pick2():
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    MODEL = "/path/to/.huggingface/hub/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb"
    O.mkdir(parents=True, exist_ok=True)
    res, reqs, ids = {}, [], []
    proc = AutoProcessor.from_pretrained(MODEL)
    for f in sorted(C75.glob("*.json")):
        c = json.load(open(f))
        i, boxes = c["id"], c["boxes"]
        if not boxes:
            res[i] = {"box_n": None, "how": "no candidates"}
            continue
        k = ordinal(c["phrase"])
        if k is not None:
            order = sorted(range(len(boxes)), key=lambda j: (boxes[j][0] + boxes[j][2]) / 2)
            res[i] = {"box_n": order[k - 1] + 1 if k <= len(order) else None, "how": f"ordinal {k} of {len(order)} left-to-right"}
            continue
        full = Image.open(C75 / f"{i}.jpg").convert("RGB")
        # crops from the unannotated region: the annotated full frame is fine for context; crops come from it too
        crops = []
        for j, b in enumerate(boxes, 1):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            s = max(160, 2 * max(b[2] - b[0], b[3] - b[1]))
            crops.append(full.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((256, 256)))
        content = [{"type": "text", "text": "Full frame with numbered boxes:"}, {"type": "image"}]
        for j in range(len(crops)):
            content += [{"type": "text", "text": f"Crop of box {j + 1}:"}, {"type": "image"}]
        content.append({"type": "text", "text": f"The edit instruction is: \"{c['instruction']}\" Which numbered box is exactly "
                                                f"\"{c['phrase']}\"? Compare the crops carefully (object type, colour, size). "
                                                f"Answer with the number only."})
        prompt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        reqs.append({"prompt": prompt, "multi_modal_data": {"image": [full] + crops}})
        ids.append(i)
    if reqs:
        frac = 0.88
        if os.environ.get("VLLM_GB"):
            import torch
            frac = min(0.9, float(os.environ["VLLM_GB"]) / (torch.cuda.get_device_properties(0).total_memory / 1e9))
        llm = LLM(MODEL, max_model_len=16384, limit_mm_per_prompt={"image": 10, "video": 0}, gpu_memory_utilization=frac, seed=0)
        outs = llm.generate(reqs, [SamplingParams(temperature=0.0, max_tokens=8)] * len(reqs))
        for i, o in zip(ids, outs):
            m = re.search(r"\d+", o.outputs[0].text)
            res[i] = {"box_n": int(m.group(0)) if m else None, "how": "vlm crops", "raw": o.outputs[0].text}
    json.dump(res, open(O / "pick2.json", "w"), indent=1)
    print(json.dumps(res, indent=0)[:3000], flush=True)


def score():
    """box centre vs the GT-identified target's source centroid at the edit frame (runs/r77/oracle.json), 25 px or
    inside the box; round 75's pick scored the same way."""
    orc = json.load(open(R / "runs/r77/oracle.json"))
    p75 = json.load(open(R / "runs/r75/pick.json"))
    p78 = json.load(open(O / "pick2.json"))
    out, n75, n78, n = {}, 0, 0, 0
    for f in sorted(C75.glob("*.json")):
        c = json.load(open(f))
        i = c["id"]
        o = orc.get(i, {})
        if not o.get("oracle"):
            continue
        u, v = o["uv_te"]
        n += 1

        def hit(p):
            b = p.get(i, {}).get("box_n")
            if not b or b > len(c["boxes"]):
                return False
            x0, y0, x1, y1 = c["boxes"][b - 1]
            return bool(x0 - 10 <= u <= x1 + 10 and y0 - 10 <= v <= y1 + 10)
        a, b = hit(p75), hit(p78)
        n75 += a
        n78 += b
        out[i] = {"r75": a, "r78": b, "how": p78.get(i, {}).get("how")}
        print(i, out[i], flush=True)
    res = {"n": n, "r75_correct": n75, "r78_correct": n78, "items": out}
    json.dump(res, open(O / "score.json", "w"), indent=1)
    print("n", n, "r75", n75, "r78", n78, flush=True)


if __name__ == "__main__":
    {"pick2": pick2, "score": score}[sys.argv[1]]()
