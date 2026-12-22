"""Null additions: put the source's hands and arms back over the pasted object (Supp. A).

Grounding DINO ("a hand. an arm.", box 0.30, text 0.25) finds hands in every source frame, SAM 2.1 segments each box,
and a mask is kept if SigLIP puts more than half of its zero-shot mass on hand labels. The kept mask is dilated by 3 px,
feathered (sigma 1.5 px) and the source is composited back over the pasted video."""
import cv2
import numpy as np
from PIL import Image

HAND_TEXT = "a hand. an arm."
HAND_LABELS = ["a human hand", "a human arm", "a hand holding an object"]
OTHER_LABELS = ["a sheet of paper", "a tablecloth", "a table", "a shirt", "a person's torso", "trousers", "a piece of clothing",
       "a wall", "a floor", "a book", "a box", "a cup", "a bottle", "a plastic bag", "a towel"]
SIGLIP = "google/siglip-so400m-patch14-384"


def _crop(f, mk):
    """the mask's bounding box padded by 10 %, pixels outside the mask grey"""
    ys, xs = np.nonzero(mk)
    H, W = mk.shape
    py, px = int(0.1 * (ys.max() - ys.min() + 1)), int(0.1 * (xs.max() - xs.min() + 1))
    y0, y1, x0, x1 = max(0, ys.min() - py), min(H, ys.max() + 1 + py), max(0, xs.min() - px), min(W, xs.max() + 1 + px)
    c = f[y0:y1, x0:x1].copy()
    c[~mk[y0:y1, x0:x1]] = 127
    return c


def hand_masks(src, detector, sam2_image_predictor, device="cuda"):
    """src: (T, h, w, 3) uint8 source frames -> (T, h, w) bool hand / arm masks."""
    import torch
    from transformers import AutoModel, AutoProcessor
    sp = AutoProcessor.from_pretrained(SIGLIP)
    sm = AutoModel.from_pretrained(SIGLIP, torch_dtype=torch.float16).to(device).eval()
    texts = [f"a photo of {t}" for t in HAND_LABELS + OTHER_LABELS]
    T, H, W = src.shape[:3]
    boxes = []
    for i in range(0, T, 9):
        boxes += detector(list(src[i:i + 9]), HAND_TEXT)
    cand = []
    for k in range(T):
        if not boxes[k]:
            continue
        b = np.array([x[:4] for x in boxes[k]], np.float32)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            sam2_image_predictor.set_image(src[k])
            mk, _, _ = sam2_image_predictor.predict(box=b, multimask_output=False)
        for mm in np.asarray(mk).reshape(-1, H, W) > 0.5:
            if mm.sum() >= 20:
                cand.append((k, mm))
    m = np.zeros((T, H, W), bool)
    for i in range(0, len(cand), 32):
        ims = [Image.fromarray(_crop(src[k], mm)) for k, mm in cand[i:i + 32]]
        inp = sp(text=texts, images=ims, padding="max_length", return_tensors="pt").to(device)
        inp["pixel_values"] = inp["pixel_values"].half()
        with torch.inference_mode():
            p = sm(**inp).logits_per_image.float().softmax(-1)[:, :len(HAND_LABELS)].sum(-1).tolist()
        for (k, mm), pk in zip(cand[i:i + 32], p):
            if pk > 0.5:
                m[k] |= mm
    return m


def composite_hands(pasted, src, hands, dilate_px=3, sigma=1.5):
    """Source pixels over the pasted video wherever a hand / arm is."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    out = pasted.copy()
    for t in range(len(pasted)):
        if not hands[t].any():
            continue
        a = cv2.GaussianBlur(cv2.dilate(hands[t].astype(np.uint8), k).astype(np.float32), (0, 0), sigma)[..., None]
        out[t] = (a * src[t] + (1 - a) * pasted[t]).round().clip(0, 255).astype(np.uint8)
    return out
