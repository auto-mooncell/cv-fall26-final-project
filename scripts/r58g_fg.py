"""Round 58g hand masks on the SOURCE of the 58f adds (pre-registered in RESEARCH.md, Round 58g):
  det   Grounding DINO base, text "a hand. an arm.", box threshold 0.30, text threshold 0.25, on all 81 source frames
        (544x960) -> runs/r58g/det/<vid>.json  [[x0, y0, x1, y1, score, label], ...] per frame
        (cosmos25 env, transformers >= 5)
  seg   SAM 2.1 large image predictor, every box of the frame, masks joined per frame
        -> runs/r58g/fg/<vid>.npz  mask = packbits of (81, 544*960)
        (void env + cache/pcve_eval_site, run from third_party/PCVE-RigidBench/eval like r52_track)
Every step skips finished videos, so a rerun resumes."""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
F = R / "runs/r58f"
O = R / "runs/r58g"
TEXT = "a hand. an arm."
BT, TT = 0.30, 0.25


def vids():
    its = json.load(open(F / "items.json"))
    return [v for v in sorted(its) if its[v]["sub"] == "addcam"]


def det():
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    mid = "IDEA-Research/grounding-dino-base"
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).cuda().eval()
    (O / "det").mkdir(parents=True, exist_ok=True)
    for vid in vids():
        dst = O / "det" / f"{vid}.json"
        if dst.exists():
            continue
        s = np.load(F / "src" / f"{vid}.npy")
        out = []
        for i in range(0, len(s), 9):
            ims = [Image.fromarray(f) for f in s[i:i + 9]]
            inp = proc(images=ims, text=[TEXT] * len(ims), return_tensors="pt").to("cuda")
            with torch.inference_mode():
                o = model(**inp)
            res = proc.post_process_grounded_object_detection(
                o, inp.input_ids, threshold=BT, text_threshold=TT, target_sizes=[(f.shape[0], f.shape[1]) for f in s[i:i + 9]])
            for r in res:
                lab = r.get("text_labels", r.get("labels"))
                out.append([[*map(float, b), float(sc), str(l)] for b, sc, l in zip(r["boxes"].tolist(), r["scores"].tolist(), lab)])
        tmp = str(dst) + ".tmp"
        json.dump(out, open(tmp, "w"))
        os.replace(tmp, dst)
        print(vid, "frames with a box", sum(bool(b) for b in out), "boxes", sum(len(b) for b in out), flush=True)


POS = ["a human hand", "a human arm", "a hand holding an object"]
NEG = ["a sheet of paper", "a tablecloth", "a table", "a shirt", "a person's torso", "trousers", "a piece of clothing",
       "a wall", "a floor", "a book", "a box", "a cup", "a bottle", "a plastic bag", "a towel"]
SIGLIP = "google/siglip-so400m-patch14-384"


def crop(f, mk):
    """the mask's bounding box padded 10 %, pixels outside the mask grey"""
    ys, xs = np.nonzero(mk)
    H, W = mk.shape
    py, px = int(0.1 * (ys.max() - ys.min() + 1)), int(0.1 * (xs.max() - xs.min() + 1))
    y0, y1, x0, x1 = max(0, ys.min() - py), min(H, ys.max() + 1 + py), max(0, xs.min() - px), min(W, xs.max() + 1 + px)
    c = f[y0:y1, x0:x1].copy()
    c[~mk[y0:y1, x0:x1]] = 127
    return c


def seg():
    """amended 2026-11-13 (RESEARCH.md, Round 58g amendment): one SAM 2 mask per box, kept only if SigLIP puts > 0.5 of
    its zero-shot softmax mass on POS (vs NEG) for the masked crop; decisions -> runs/r58g/fg_verify/<vid>.json"""
    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from transformers import AutoModel, AutoProcessor
    pred = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                                         str(R / "weights/sam2.1/sam2.1_hiera_large.pt"), device="cuda"))
    cd = os.path.expanduser("~/.cache/huggingface/hub")
    sp = AutoProcessor.from_pretrained(SIGLIP, cache_dir=cd)
    sm = AutoModel.from_pretrained(SIGLIP, cache_dir=cd, torch_dtype=torch.float16).cuda().eval()
    texts = [f"a photo of {t}" for t in POS + NEG]
    (O / "fg").mkdir(parents=True, exist_ok=True)
    (O / "fg_verify").mkdir(parents=True, exist_ok=True)
    for vid in vids():
        dst = O / "fg" / f"{vid}.npz"
        dp = O / "det" / f"{vid}.json"
        if dst.exists() or not dp.exists():
            continue
        s = np.load(F / "src" / f"{vid}.npy")
        boxes = json.load(open(dp))
        T, H, W = s.shape[:3]
        cand = []                                  # (frame, box index, mask)
        for k in range(T):
            if not boxes[k]:
                continue
            b = np.array([x[:4] for x in boxes[k]], np.float32)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred.set_image(s[k])
                mk, _, _ = pred.predict(box=b, multimask_output=False)
            for j, mm in enumerate(np.asarray(mk).reshape(-1, H, W) > 0.5):
                if mm.sum() >= 20:
                    cand.append((k, j, mm))
        pp = []
        for i in range(0, len(cand), 32):
            ims = [Image.fromarray(crop(s[k], mm)) for k, _, mm in cand[i:i + 32]]
            inp = sp(text=texts, images=ims, padding="max_length", return_tensors="pt").to("cuda")
            inp["pixel_values"] = inp["pixel_values"].half()
            with torch.inference_mode():
                lg = sm(**inp).logits_per_image.float()
            pp += lg.softmax(-1)[:, :len(POS)].sum(-1).tolist()
        m = np.zeros((T, H, W), bool)
        log = []
        for (k, j, mm), p in zip(cand, pp):
            keep = p > 0.5
            if keep:
                m[k] |= mm
            log.append({"frame": k, "box": j, "label": boxes[k][j][5], "area": round(float(mm.mean()), 4),
                        "p_hand": round(p, 3), "keep": bool(keep)})
        json.dump(log, open(O / "fg_verify" / f"{vid}.json", "w"))
        tmp = str(dst)[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, mask=np.packbits(m.reshape(T, -1), axis=1), shape=np.array([T, H, W]))
        os.replace(tmp, dst)
        print(vid, "masks kept %d / %d" % (sum(x["keep"] for x in log), len(log)), "mask frac %.4f" % m.mean(),
              "frames with mask", int(m.any((1, 2)).sum()), flush=True)


def load(vid):
    z = np.load(O / "fg" / f"{vid}.npz")
    T, H, W = z["shape"]
    return np.unpackbits(z["mask"], axis=1)[:, :H * W].reshape(T, H, W).astype(bool)


if __name__ == "__main__":
    {"det": det, "seg": seg}[sys.argv[1]]()
