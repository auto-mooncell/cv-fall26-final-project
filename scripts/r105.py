"""Round 105 (design audit 11-15, finding 6): the PCVE delete target was runs/r93/oracle.json = the source track with no
partner in the GROUND-TRUTH edited video (r77b). VPE grounds the target from the instruction. Replacement, no edited
video used: Qwen3-VL-32B reads the benchmark's English instruction and one source frame with a numbered box around
every tracked body (and the round-85 static-detector box when there is one) and names the box(es) it refers to.
  frames (cosmos25)  -> runs/r105/frames/<id>.jpg, runs/r105/cands/<id>.json  {number: track name}
  ground (vllm_q3vl) -> runs/r105/ground.json  {id: {"answer": raw, "target": name | None}}
  compare            -> prints VLM target vs oracle.json (DELETE) / resolve85 (SET)"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path[:0] = [str(R / "scripts"), str(R / "src")]
O = R / "runs/r105"
BM = R / "data/benchmarks/PCVE-RigidBench-full"
R93 = {"air_hockey_chain__edit_remove_middle_mallet", "ball_block__edit_remove_block",
       "ball_block__edit_remove_block_after_impact", "picnic_apple_ball__edit_remove_apple"}
ASK = ("This is one frame of a video. Every tracked object has a numbered box. Edit instruction for the video: "
       "\"{ins}\"\nWhich numbered box is the object this instruction refers to? Look at the objects themselves "
       "(colour, kind, position in the scene, order in a row or chain). Reply with only the number.")


def cases():
    import r104
    return {i: k for k in ("DELETE", "SET") for i in r104.ids(k)}


def tracks_of(i):
    """source tracks exactly as the pipeline loads them (R93_EXTRA for the four round-93 cases)"""
    import oracle_sprites as OS
    import r60
    import tracks as TR
    e = r60.manifest()[i]
    os.environ.pop("R93_EXTRA", None)
    if i in R93:
        os.environ["R93_EXTRA"] = "1"
    gts = sorted(OS.CACHE.glob(f"{e['scene']}__{e['case_id']}__*.v2.npz"))
    key = gts[0].name.split("__")[-1] if gts else None
    sf = OS.CACHE / f"{e['scene']}__SRC__{e['source_case_id']}__{key}" if key else None
    if sf is None or not sf.exists():
        c = sorted(OS.CACHE.glob(f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz"),
                   key=lambda f: -len({k.split("__")[0] for k in np.load(f).files}))
        sf = c[0]
    st = TR.dedupe(OS.tracks(sf))
    os.environ.pop("R93_EXTRA", None)
    return e, st


def frames():
    import cv2
    import r66
    (O / "frames").mkdir(parents=True, exist_ok=True)
    (O / "cands").mkdir(parents=True, exist_ok=True)
    stat = json.load(open(R / "runs/r85/static.json")) if (R / "runs/r85/static.json").exists() else {}
    for i, kind in sorted(cases().items()):
        e, st = tracks_of(i)
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        src, _ = r66.read(BM / e["source_video"])
        names = [n for n in sorted(st) if (st[n]["area"] > 0).any()]
        # the frame: t_e if every body is visible there, else the frame with the most visible bodies
        vis = lambda t: sum(st[n]["area"][t] > 0 for n in names)
        T = min(len(src), len(st[names[0]]["area"]))
        tg = t_e if vis(t_e) == len(names) else max(range(T), key=lambda t: (vis(t), -abs(t - t_e)))
        img = src[tg].copy()
        cand = {}
        boxes = []
        for n in names:
            ts = [tg] if st[n]["area"][tg] > 0 else [t for t in range(T) if st[n]["area"][t] > 0][:1]
            m = st[n]["mask"][ts[0]]
            ys, xs = np.nonzero(m)
            if not len(xs):
                continue
            sx, sy = img.shape[1] / m.shape[1], img.shape[0] / m.shape[0]
            boxes.append((n, int(xs.min() * sx), int(ys.min() * sy), int((xs.max() + 1) * sx), int((ys.max() + 1) * sy)))
        if kind == "SET" and i in stat and stat[i].get("box"):
            x0, y0, x1, y1 = (int(v) for v in stat[i]["box"])
            boxes.append((e.get("object_id"), x0, y0, x1, y1))
        for k, (n, x0, y0, x1, y1) in enumerate(boxes, 1):
            cand[k] = n
            cv2.rectangle(img, (x0, y0), (x1, y1), (255, 0, 255), 2)
            cv2.rectangle(img, (x0, max(y0 - 26, 0)), (x0 + 26, max(y0, 26)), (255, 0, 255), -1)
            cv2.putText(img, str(k), (x0 + 5, max(y0, 26) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(O / "frames" / f"{i}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        ins = e["prompts"]["quantitative"]["en"]
        json.dump({"kind": kind, "frame": tg, "instruction": ins, "cand": cand}, open(O / "cands" / f"{i}.json", "w"), indent=1)
        print(i, kind, "frame", tg, cand, flush=True)


def ground():
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    MODEL = "/path/to/.huggingface/hub/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb"
    proc = AutoProcessor.from_pretrained(MODEL)
    reqs, keys = [], []
    for f in sorted((O / "cands").glob("*.json")):
        c = json.load(open(f))
        img = Image.open(O / "frames" / f"{f.stem}.jpg").convert("RGB")
        content = [{"type": "image"}, {"type": "text", "text": ASK.format(ins=c["instruction"])}]
        reqs.append({"prompt": proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                        add_generation_prompt=True), "multi_modal_data": {"image": [img]}})
        keys.append(f.stem)
    import torch
    frac = min(0.9, float(os.environ.get("VLLM_GB", "90")) / (torch.cuda.get_device_properties(0).total_memory / 1e9))
    llm = LLM(MODEL, max_model_len=8192, limit_mm_per_prompt={"image": 1, "video": 0}, gpu_memory_utilization=frac, seed=0)
    outs = llm.generate(reqs, [SamplingParams(temperature=0.0, max_tokens=8)] * len(reqs))
    res = {}
    for i, o in zip(keys, outs):
        a = o.outputs[0].text.strip()
        c = json.load(open(O / "cands" / f"{i}.json"))["cand"]
        m = re.search(r"\d+", a)
        res[i] = {"answer": a, "target": c.get(m.group(0)) if m else None}
    json.dump(res, open(O / "ground.json", "w"), indent=1)
    print("grounded", len(res), flush=True)


def compare():
    import r85
    orc = json.load(open(R / "runs/r93/oracle.json"))
    g = json.load(open(O / "ground.json"))
    for i, kind in sorted(cases().items()):
        v = g.get(i, {}).get("target")
        if kind == "DELETE":
            ref = orc.get(i, {}).get("oracle")
        else:
            case, _ = r85.load85(r85.sets()[i])
            ref = case["inputs"]["__inserted__"]["target"] if case and "__inserted__" in case["inputs"] else None
        print(f"{kind:6s} {i:62s} vlm={v!s:20s} old={ref!s:20s}{'' if v == ref else '  <-- DIFF'}", flush=True)


if __name__ == "__main__":
    {"frames": frames, "ground": ground, "compare": compare}[sys.argv[1]]()
