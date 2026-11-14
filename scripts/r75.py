"""Round 75: PCVE delete audit. R0 = removal-only control with the target resolved from the instruction.
  cands  (void env)   GroundingDINO candidates for the instruction's object on the source edit frame -> runs/r75/cands/<id>.json/.jpg
  pick   (vllm env)   Qwen3-VL-32B picks the numbered box that is the instruction's object -> runs/r75/pick.json
  track  (void env)   SAM2.1 propagates the picked box from the edit frame -> runs/r75/masks/<id>.npz (packed 720p)
  remove (cosmos25)   MiniMax-Remover (round-57 settings) on the source with the target masked from the edit frame on;
                      composite: source before the edit frame and outside the dilated mask -> predictions/r75_R0/videos
Nothing here reads the edited (GT) video or its tracks."""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
BM = R / "data/benchmarks/PCVE-RigidBench-full"
ER = R / "runs/r55/eval_root"
O = R / "runs/r75"
W, H = 1280, 720


def deletes():
    return [e for e in json.load(open(BM / "benchmark_manifest.json"))["edits"] if e["edit_kind"] == "DELETE"]


def gid(e):
    return f"{e['scene']}__{e['case_id']}"


def phrase(e):
    t = e["prompts"]["quantitative"]["en"]
    m = re.search(r"remove (?:the |both |all )?(.+?) from the scene", t, re.I)
    return (m.group(1) if m else e["object_id"].replace("_", " ")).strip()


def read(p):
    import av
    with av.open(str(p)) as c:
        fps = float(c.streams.video[0].average_rate)
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)]), fps


def t_edit(e):
    return max(int(e.get("applies_from_frame") or 1) - 1, 0)


def cands():
    import torch
    from PIL import Image, ImageDraw
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").to("cuda").eval()
    (O / "cands").mkdir(parents=True, exist_ok=True)
    for e in deletes():
        i = gid(e)
        src, _ = read(BM / e["source_video"])
        fr = src[t_edit(e)]
        ph = phrase(e)
        words = ph.split()
        texts = [ph] + ([words[-1]] if len(words) > 1 else []) + ([" ".join(words[-2:])] if len(words) > 2 else [])
        boxes, scores = [], []
        img = Image.fromarray(fr)
        for tx in texts:
            with torch.inference_mode():
                inp = proc(images=img, text=tx.lower() + ".", return_tensors="pt").to("cuda")
                out = gd(**inp)
            r = proc.post_process_grounded_object_detection(out, threshold=0.2, text_threshold=0.2, target_sizes=[img.size[::-1]])[0]
            for b, s in zip(r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()):
                if (b[2] - b[0]) * (b[3] - b[1]) > 0.5 * W * H:
                    continue
                boxes.append(b.tolist())
                scores.append(float(s))
        keep = []  # NMS IoU 0.6, high score first
        for k in np.argsort(-np.array(scores)) if scores else []:
            b = np.array(boxes[k])
            ok = True
            for j in keep:
                c = np.array(boxes[j])
                ix = max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1]))
                u = (b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - ix
                if u > 0 and ix / u > 0.6:
                    ok = False
                    break
            if ok:
                keep.append(int(k))
            if len(keep) >= 8:
                break
        cb = [boxes[k] for k in keep]
        im = img.copy()
        d = ImageDraw.Draw(im)
        for n, b in enumerate(cb, 1):
            d.rectangle(b, outline=(255, 0, 255), width=4)
            d.rectangle([b[0], b[1] - 26, b[0] + 30, b[1]], fill=(255, 0, 255))
            d.text((b[0] + 8, b[1] - 24), str(n), fill=(255, 255, 255))
        im.save(O / "cands" / f"{i}.jpg", quality=92)
        json.dump({"id": i, "phrase": ph, "texts": texts, "t_e": t_edit(e), "boxes": cb, "instruction": e["prompts"]["quantitative"]["en"]},
                  open(O / "cands" / f"{i}.json", "w"))
        print(i, ph, len(cb), flush=True)


def pick():
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    MODEL = "/path/to/.huggingface/hub/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb"
    proc = AutoProcessor.from_pretrained(MODEL)
    frac = 0.88
    if os.environ.get("VLLM_GB"):
        import torch
        frac = min(0.9, float(os.environ["VLLM_GB"]) / (torch.cuda.get_device_properties(0).total_memory / 1e9))
    llm = LLM(MODEL, max_model_len=16384, limit_mm_per_prompt={"image": 1, "video": 0}, gpu_memory_utilization=frac, seed=0)
    reqs, ids = [], []
    for f in sorted((O / "cands").glob("*.json")):
        c = json.load(open(f))
        if not c["boxes"]:
            continue
        txt = (f"The image is one frame of a video. Numbered magenta boxes mark candidate objects. The edit instruction is: "
               f"\"{c['instruction']}\" Which numbered box contains exactly the object to remove (\"{c['phrase']}\")? "
               f"If several boxes cover the same object, give the tightest. Answer with the number only.")
        content = [{"type": "image"}, {"type": "text", "text": txt}]
        prompt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        reqs.append({"prompt": prompt, "multi_modal_data": {"image": [Image.open(O / "cands" / f"{c['id']}.jpg").convert("RGB")]}})
        ids.append(c["id"])
    outs = llm.generate(reqs, [SamplingParams(temperature=0.0, max_tokens=8)] * len(reqs))
    res = {}
    for i, o in zip(ids, outs):
        m = re.search(r"\d+", o.outputs[0].text)
        res[i] = {"raw": o.outputs[0].text, "box_n": int(m.group(0)) if m else None}
        print(i, res[i], flush=True)
    json.dump(res, open(O / "pick.json", "w"), indent=1)


def track():
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    from PIL import Image
    pred = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", str(R / "weights/sam2.1/sam2.1_hiera_large.pt"), device="cuda")
    pk = json.load(open(O / "pick.json"))
    (O / "masks").mkdir(parents=True, exist_ok=True)
    import shutil
    import tempfile
    for e in deletes():
        i = gid(e)
        out = O / "masks" / f"{i}.npz"
        if out.exists() or i not in pk or not pk[i]["box_n"]:
            continue
        c = json.load(open(O / "cands" / f"{i}.json"))
        n = pk[i]["box_n"]
        if not 1 <= n <= len(c["boxes"]):
            continue
        box = np.array(c["boxes"][n - 1], np.float32)
        src, _ = read(BM / e["source_video"])
        T, te = len(src), c["t_e"]
        tmp = Path(tempfile.mkdtemp(prefix="r75_"))
        for k in range(te, T):
            Image.fromarray(src[k]).save(tmp / f"{k - te:05d}.jpg", quality=95)
        m = np.zeros((T, H, W), bool)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = pred.init_state(video_path=str(tmp), offload_video_to_cpu=True, offload_state_to_cpu=True)
            pred.add_new_points_or_box(inference_state=st, frame_idx=0, obj_id=1, box=box)
            for fi, oids, lg in pred.propagate_in_video(st):
                mm = (lg[0] > 0).cpu().numpy().squeeze()
                if mm.shape != (H, W):
                    import cv2
                    mm = cv2.resize(mm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                m[te + fi] = mm
            pred.reset_state(st)
        shutil.rmtree(tmp, ignore_errors=True)
        np.savez_compressed(out, m=np.packbits(m), shape=np.array(m.shape), box=box)
        print(i, "track", int(m[te:].sum() / max(1, T - te)), flush=True)


def remove():
    import cv2
    import torch
    from PIL import Image
    sys.path.insert(0, str(R / "third_party/MiniMax-Remover"))
    WTS = R / "weights/minimax-remover"
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import UniPCMultistepScheduler
    from pipeline_minimax_remover import Minimax_Remover_Pipeline
    from transformer_minimax_remover import Transformer3DModel
    pipe = Minimax_Remover_Pipeline(transformer=Transformer3DModel.from_pretrained(str(WTS / "transformer"), torch_dtype=torch.float16),
                                    vae=AutoencoderKLWan.from_pretrained(str(WTS / "vae"), torch_dtype=torch.float16),
                                    scheduler=UniPCMultistepScheduler.from_pretrained(str(WTS / "scheduler"))).to("cuda")
    sys.path.insert(0, str(R / "scripts"))
    import r66
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    for e in deletes():
        i = gid(e)
        dst = ER / "predictions/r75_R0/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if dst.exists():
            continue
        src, fps = read(BM / e["source_video"])
        T = len(src)
        f = O / "masks" / f"{i}.npz"
        if not f.exists():  # unresolved target: the output is the source (counted as a failure, not dropped)
            dst.parent.mkdir(parents=True, exist_ok=True)
            r66.write(dst, src, fps, "12")
            print(i, "no target -> source", flush=True)
            continue
        z = np.load(f)
        m = np.unpackbits(z["m"])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)
        md = np.stack([cv2.dilate(x.astype(np.uint8), k) > 0 for x in m])
        NF = ((T - 1 + 3) // 4) * 4 + 1
        idx = [min(t, T - 1) for t in range(NF)]
        img = torch.from_numpy(np.stack([np.asarray(Image.fromarray(src[q]).resize((832, 480), Image.BICUBIC)) for q in idx])).float() / 127.5 - 1.0
        mk = torch.from_numpy(np.stack([np.asarray(Image.fromarray(md[q].astype(np.uint8) * 255).resize((832, 480), Image.NEAREST)) > 127
                                        for q in idx])[..., None].astype(np.float32))
        out = pipe(images=img, masks=mk, num_frames=NF, height=480, width=832, num_inference_steps=12,
                   generator=torch.Generator("cuda").manual_seed(42), iterations=6).frames[0]
        rem = r66.rs((np.asarray(out)[:T] * 255).round().clip(0, 255).astype(np.uint8), W, H)
        comp = src.copy()
        for t in range(T):
            if md[t].any():
                a = cv2.GaussianBlur(md[t].astype(np.float32), (0, 0), 4)[..., None]
                comp[t] = (a * rem[t] + (1 - a) * src[t]).round().clip(0, 255).astype(np.uint8)
        dst.parent.mkdir(parents=True, exist_ok=True)
        r66.write(dst, comp, fps, "12")
        print(i, "R0 written", flush=True)


if __name__ == "__main__":
    {"cands": cands, "pick": pick, "track": track, "remove": remove}[sys.argv[1]]()
