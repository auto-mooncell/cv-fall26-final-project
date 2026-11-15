"""Round 84: the delete prompt contradicted the edit. Every QZ / G delete render used runs/r55b/s2/inputs_B/<id>/prompt.txt
= a VLM caption of the SOURCE clip (it names and places the object to be deleted) + the round-55 layer text (for
ball_box_rebound remove_target: "the soccer ball remains stationary", "the pink ball rolls ... to the left", i.e. the
source outcome). One change here: the prompt is a static description of the scene AFTER the deletion, written by
Qwen3-VL-32B from the condition video (the target removed by ROSE) at frame t_e + 8, no motion words. Paths, regions,
condition and proxy videos are unchanged (QZ85x / G85w inputs).
  caption (vllm env) -> runs/r84/prompts/<id>.txt
  prep    (CPU)      -> runs/r84/inputs_{QZ,G}/<id> (links + new prompt.txt), runs/r84/zones_QZ (links)
  root ARM BASE (CPU) -> predictions/s2_<ARM> (cases without a round-84 render link s2_<BASE>)"""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
O = R / os.environ.get("R84_OUT", "runs/r84")  # round 85 reuses the captioner for SET edits
KIND = os.environ.get("R84_KIND", "DELETE")
BM = R / "data/benchmarks/PCVE-RigidBench-full"
ASK = ("This is one frame of a video. Describe the scene for a video generator in 3 to 4 sentences: the setting and "
       "surface, then every visible object with its colour, size and position in the frame. Describe only what is "
       "visible in this frame. Do not describe any motion, events or what happens next.")


def deletes():
    return {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(BM / "benchmark_manifest.json"))["edits"]
            if e["edit_kind"] == KIND}


def cond_dir(i):
    for d in (R / "runs/r80/inputs_QZx" / i, R / "runs/r80/inputs_QZw" / i, R / "runs/r80/inputs_Gw" / i, R / "runs/r60/inputs_QZ" / i):
        if (d / "none.mp4").exists():
            return d
    return None


def frames():
    """(cosmos25) the condition frame t_e + 8 of each delete -> runs/r84/frames/<id>.jpg (the vllm env has no av)"""
    import av
    from PIL import Image
    (O / "frames").mkdir(parents=True, exist_ok=True)
    for i, e in deletes().items():
        d = cond_dir(i)
        if d is None:
            print(i, "no condition video", flush=True)
            continue
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        with av.open(str(d / "none.mp4")) as c:
            fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        Image.fromarray(fr[min(t_e + 8, len(fr) - 1)]).save(O / "frames" / f"{i}.jpg", quality=95)
    print("frames", len(list((O / "frames").glob("*.jpg"))), flush=True)


def caption():
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    MODEL = "/path/to/.huggingface/hub/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb"
    proc = AutoProcessor.from_pretrained(MODEL)
    (O / "prompts").mkdir(parents=True, exist_ok=True)
    reqs, ids = [], []
    keys = sorted(f.stem for f in (O / "frames").glob("*.jpg")) if os.environ.get("R84_ANYFRAMES") == "1" else deletes()
    for i in keys:  # round 97: R84_ANYFRAMES=1 captions every frame in O/frames (VOID clips are not PCVE deletes)
        f = O / "frames" / f"{i}.jpg"
        if not f.exists():
            continue
        img = Image.open(f).convert("RGB")
        content = [{"type": "image"}, {"type": "text", "text": ASK}]
        prompt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        reqs.append({"prompt": prompt, "multi_modal_data": {"image": [img]}})
        ids.append(i)
    frac = 0.88
    if os.environ.get("VLLM_GB"):
        import torch
        frac = min(0.9, float(os.environ["VLLM_GB"]) / (torch.cuda.get_device_properties(0).total_memory / 1e9))
    llm = LLM(MODEL, max_model_len=8192, limit_mm_per_prompt={"image": 1, "video": 0}, gpu_memory_utilization=frac, seed=0)
    outs = llm.generate(reqs, [SamplingParams(temperature=0.0, max_tokens=300)] * len(reqs))
    for i, o in zip(ids, outs):
        (O / "prompts" / f"{i}.txt").write_text(o.outputs[0].text.strip() + "\n")
        print(i, o.outputs[0].text.strip()[:160], flush=True)


def prep():
    n = 0
    for arm, srcs in (("QZ", ("inputs_QZx", "inputs_QZw")), ("G", ("inputs_Gw",))):
        for i in deletes():
            p = O / "prompts" / f"{i}.txt"
            d = next((R / "runs/r80" / s / i for s in srcs if (R / "runs/r80" / s / i / "src.mp4").exists()), None)
            if d is None or not p.exists():
                continue
            o = O / f"inputs_{arm}" / i
            o.mkdir(parents=True, exist_ok=True)
            for g in ("src.mp4", "none.mp4", "meta.json"):
                if not (o / g).exists():
                    os.symlink(os.path.realpath(d / g), o / g)
            (o / "prompt.txt").write_text(p.read_text())
            n += 1
    (O / "zones_QZ").mkdir(parents=True, exist_ok=True)
    for f in (R / "runs/r81/zones").glob("*.npz"):
        if not (O / "zones_QZ" / f.name).exists():
            os.symlink(os.path.realpath(f), O / "zones_QZ" / f.name)
    print("prepared", n, flush=True)


def root(arm, base):
    import av
    from PIL import Image
    for i, e in deletes().items():
        p = O / f"h3_{arm}" / f"{i}__f1_s42.npz"
        dst = R / f"runs/r55/eval_root/predictions/s2_{arm}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            old = R / f"runs/r55/eval_root/predictions/s2_{base}/videos" / e["scene"] / f"{e['case_id']}.mp4"
            if old.exists():
                os.symlink(os.path.realpath(old), dst)
            continue
        g = np.load(p)["gen"]
        with av.open(str(dst), "w") as c:
            s = c.add_stream("libx264", rate=24)
            s.width, s.height, s.pix_fmt = 1280, 720, "yuv420p"
            s.options = {"crf": "18"}
            for f in g[:96]:
                for pk in s.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                    c.mux(pk)
            for pk in s.encode():
                c.mux(pk)
    print("root", arm, "done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "root":
        root(sys.argv[2], sys.argv[3])
    else:
        {"frames": frames, "caption": caption, "prep": prep}[sys.argv[1]]()
