"""Consequence as text (Sec. 3.1 and Supp. A).

1. Whether an edit has a consequence is decided from the source tracks, without a language model:
   - hit_from_mover: the mover touches the removed object (dilated by 0.3 sqrt(area)) in >= 2 consecutive frames after
     the edit; without a mover track, hit_from_object_track decides (the removed object's mask changes, or moving pixels
     reach it).
   - contact_time: whether and when the mover reaches the inserted object.
2. For an edit with a consequence, a vision-language model watches the source clip, including its future after the
   edit, and writes how the affected objects move; for insertions it receives the measured contact as a fact."""
import re

import cv2
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

# ---------------------------------------------------------------------------------------------------------------- rules


def _longest_run(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def hit_from_mover(removed, mover, t_e=11, dil=0.3, min_run=2):
    """removed, mover: (T, h, w) bool SAM 2 masks (mover None if no mover was found). Contact at t > t_e: the mover
    overlaps the removed object's mask of frame t (frame t_e's if empty) dilated by dil * sqrt(area at t_e) px."""
    if mover is None or not mover[t_e + 1:].any():
        return None
    T = min(len(removed), len(mover))
    a = int(removed[t_e].sum())
    r = max(1, int(round(dil * a ** 0.5)))
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    c = []
    for t in range(t_e + 1, T):
        ref = removed[t] if removed[t].any() else removed[t_e]
        c.append(bool((mover[t] & (cv2.dilate(ref.astype(np.uint8), kk) > 0)).any()))
    return _longest_run(c) >= min_run


def hit_from_object_track(src, removed, t_e=11, iou_t=0.6, mov_t=25, frac_t=0.05, run=3, dil=0.15, ok=None):
    """Rule used when no mover is tracked. src: (T, h, w, 3) frames and removed: (T, h, w) bool masks, both in frame-t_e
    coordinates (stabilised for a moving camera, with `ok` marking valid pixels). Hit if
      A: IoU(m_t, m_te) < iou_t in >= run consecutive frames after t_e, or
      B: moving pixels (max_RGB |x_t - x_{t-2}| > mov_t) cover >= frac_t of m_te dilated by dil sqrt(area) px
         in >= run consecutive frames.
    Everything is evaluated at 640 x 360 (frames INTER_AREA, masks nearest)."""
    T = min(len(src), len(removed))
    if ok is None:
        ok = np.ones(removed.shape[:3], bool)
    size = (640, 360)
    src = np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in src[:T]])
    removed = np.stack([cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 for m in removed[:T]])
    ok = np.stack([cv2.resize(o.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 for o in ok[:T]])
    m0 = removed[t_e]
    a = int(m0.sum())
    if a == 0:
        return None
    iou = [(removed[t] & m0).sum() / max(1, (removed[t] | m0).sum()) for t in range(t_e + 1, T)]
    r = max(1, int(round(dil * a ** 0.5)))
    D = cv2.dilate(m0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    s = src.astype(np.int16)
    frac = []
    for t in range(t_e + 1, T):
        mv = (np.abs(s[t] - s[t - 2]).max(-1) > mov_t) & ok[t] & ok[t - 2]
        d = D & ok[t] & ok[t - 2]
        frac.append(float((mv & d).sum() / max(1, d.sum())))
    return _longest_run([x < iou_t for x in iou]) >= run or _longest_run([x >= frac_t for x in frac]) >= run


def _moving(frame, bg, thr=30, min_px=60):
    """moving pixels against the clip's median frame: mean_RGB |frame - median| > thr, eroded (MinFilter 3),
    components >= min_px"""
    d = (np.abs(frame.astype(np.float32) - bg).mean(-1) > thr).astype(np.uint8) * 255
    mv = np.asarray(Image.fromarray(d).filter(ImageFilter.MinFilter(3))) > 0
    lab, n = ndimage.label(mv)
    if not n:
        return mv
    sz = ndimage.sum(mv, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.nonzero(sz >= min_px)[0])


def added_object_mask(edited_frame, src_frame, thr=24):
    """The inserted object's pixels in frame t_e: mean_RGB |edited - source| blurred (sigma 1.5) > thr, closed
    (MaxFilter 7, MinFilter 7), holes filled, convex hull."""
    x = np.abs(edited_frame.astype(np.int16) - src_frame.astype(np.int16)).mean(-1).clip(0, 255).astype(np.uint8)
    m = np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(1.5))) > thr
    m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(7))
                   .filter(ImageFilter.MinFilter(7))) > 127
    m = ndimage.binary_fill_holes(m)
    if m.sum() < 3:
        return m
    ys, xs = np.nonzero(m)
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
    out = np.zeros(m.shape, np.uint8)
    cv2.fillPoly(out, [hull], 1)
    return out > 0


def contact_time(src, added_mask, t_e=11, fps=24, ok=None):
    """src: (T, h, w, 3) source frames in frame-t_e coordinates (stabilised for a moving camera, with `ok` marking the
    pixels each frame shows); added_mask: (h, w) bool, the inserted object's pixels in frame t_e. A moving blob reaches
    the object at frame k if it overlaps the object's region by >= 20 px, is not falling (its bottom moves down by at
    most max(4, |dx|) px since k-1) and its bottom lies within max(8, 0.3 h) px of the object's lowest row.
    Returns the time of the first contact after the edit in seconds, or None (also when the mask is empty)."""
    if not added_mask.any():
        return None
    reg = np.asarray(Image.fromarray(added_mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(7))) > 0
    ys, _ = np.nonzero(added_mask)
    y_add = int(ys.max())
    src = src.astype(np.float32)
    if ok is not None:
        # pixels a frame does not show are replaced by the median over the frames that do show them
        med = np.nanmedian(np.where(ok[..., None], src, np.nan), 0)
        med = np.where(np.isnan(med), np.median(src, 0), med)
        src = np.where(ok[..., None], src, med[None].round())
    bg = np.median(src[::2], 0)
    prev = None
    for k in range(t_e + 1, len(src)):
        mv = _moving(src[k], bg)
        lab, _ = ndimage.label(mv)
        ids = np.unique(lab[reg & mv])
        b = np.isin(lab, ids[ids > 0])
        if int((b & reg).sum()) < 20:
            prev = None
            continue
        by, bx = np.nonzero(b)
        bot, xc, h = int(by.max()), float(bx.mean()), int(by.max() - by.min() + 1)
        falling = prev is not None and (bot - prev[0]) > max(4, abs(xc - prev[1]))
        if not falling and abs(bot - y_add) <= max(8, 0.3 * h):
            return (k - t_e) / fps
        prev = (bot, xc)
    return None

# ---------------------------------------------------------------------------------------------------------- text


# frames shown to the VLM: six of the first 0.5 s of the edited video, eight of the source over the next 3.5 s
EDITED_FRAMES = (0, 2, 4, 6, 8, 11)
SOURCE_FUTURE_FRAMES = (20, 32, 44, 56, 68, 80, 90, 95)

CAPTION_PROMPT = ("Describe this scene for a video generator in 1-2 plain sentences: the setting and every object with its "
           "colour and position. Do not describe motion or the camera.")

REMOVAL_PROMPT = (
    "The first 6 images are frames, in time order, from the first 0.5 seconds of an edited video filmed by a fixed camera. "
    "Scene (after the edit): {scene}\nThe user changed the video at this moment: {edit}.\nThe next 8 images show what "
    "happened in the ORIGINAL video, without the edit, during the following 3.5 seconds.\n"
    "Answer in three short steps.\n"
    "Step 1 (original): which objects moved in the original video, and did any moving object touch, hit or get stopped "
    "by the object the user removed, or pass the place where the user added something?\n"
    "Step 2 (what changes): a moving object that was stopped, slowed or turned back by a removed object now keeps moving "
    "the way it was moving; for a moving object that will reach an added object, compare their sizes and weights to "
    "decide whether the moving object stops or bounces back and whether the added object moves; everything the edit "
    "does not touch happens as in the original.\n"
    "Step 3: write 'Prediction:' followed by 1-2 plain sentences describing only what physically happens in the EDITED "
    "video in the next 3.5 seconds: which objects move, where they go, what they hit, whether anything falls, tips "
    "over, bounces or stops, and where things end up. Do not mention the edit, the original video, or objects that are "
    "no longer in the scene.")

INSERTION_PROMPT = (
    "The first 6 images are frames, in time order, from the first 0.5 seconds of an edited video filmed by a fixed "
    "camera. Scene (after the edit): {scene}\nThe user ADDED an object at this moment: {edit}. This object was NOT in "
    "the original video.\nThe next 8 images show what happened in the ORIGINAL video, without the added object, "
    "during the following 3.5 seconds.\n"
    "Measured from the original video (this is reliable; do not re-judge it): {fact}\n"
    "Answer in two short steps.\n"
    "Step 1 (original): which object moved in the original video, along which path, and where did it end up?\n"
    "Step 2: write 'Prediction:' followed by 1-2 plain sentences describing only what physically happens in the EDITED "
    "video in the next 3.5 seconds, using the measured fact. If the moving object reaches the added object, compare "
    "their sizes and weights to decide whether it stops, bounces back, lands on top of it or pushes it, and say what "
    "happens afterwards (anything it reached later in the original is not reached if it is stopped). If it does not "
    "reach it, everything happens as in the original video and the added object is not touched. Do not mention the "
    "edit, the original video or the measurement.")
CONTACT_FACT = ("the {mover} reaches the exact place where the added object now stands about {t:.1f} s after this moment, "
            "so in the edited video it runs into the added object there.")
NO_CONTACT_FACT = "the {mover} never reaches the place where the added object now stands, so it does not touch the added object."

PROMPT_SUFFIX = (" The camera does not move. Everything moves according to real-world physics; objects that touch each "
                  "other react naturally. Realistic, sharp, natural lighting.")


class VLM:
    """Qwen3.5 / Qwen3-VL through transformers, greedy decoding, images then text in one user turn."""

    def __init__(self, path, kind="qwen3.5"):
        import torch
        from transformers import AutoProcessor
        if kind == "qwen3.5":
            from transformers import Qwen3_5ForConditionalGeneration as M
        else:
            from transformers import Qwen3VLForConditionalGeneration as M
        self.kind = kind
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = M.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()

    def ask(self, images, text, max_new=600):
        import torch
        msgs = [{"role": "user", "content": [{"type": "image", "image": i} for i in images] + [{"type": "text", "text": text}]}]
        kw = {"enable_thinking": False} if self.kind == "qwen3.5" else {}
        inp = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                            return_tensors="pt", **kw).to("cuda")
        with torch.no_grad():
            g = self.model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        t = self.proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        t = t.split("</think>")[-1] if "</think>" in t else re.sub(r"<think>.*", "", t, flags=re.S)
        return t.strip()


def keep_prediction(text):
    """Keep the text after 'Prediction:' and drop sentences that mention the original video."""
    t = text.split("Prediction:")[-1].strip()
    sents = [s for s in re.split(r"(?<=[.!?])\s+", t) if s and "original" not in s.lower()]
    out = [re.sub(r"^In the edited video,\s*", "", s) for s in sents]
    return " ".join(s[:1].upper() + s[1:] for s in out)


def _small(a):
    return Image.fromarray(a).resize((640, 360), Image.BICUBIC)


FIXED_CAMERA = "A fixed camera films the following scene. "
MOVING_CAMERA = "A handheld camera, moving slowly to follow the action, films the following scene. "


def state_line(captioner, edited_frame, camera=FIXED_CAMERA):
    """The generator's state line: an opening that names the camera plus a caption of the edited frame. The full line
    is also the {scene} of the consequence prompts."""
    return camera + captioner.ask([Image.fromarray(edited_frame)], CAPTION_PROMPT, max_new=100).strip()


def consequence_text(vlm, edited, src, scene, edit_words, insertion=False, mover=None, contact_s=None):
    """edited / src: (T, h, w, 3) edited and source clips (edit at frame 11); returns the cleaned 1-3 sentences."""
    ims = [_small(edited[j]) for j in EDITED_FRAMES] + [_small(src[min(j, len(src) - 1)]) for j in SOURCE_FUTURE_FRAMES]
    if insertion:
        fact = (CONTACT_FACT.format(mover=mover, t=max(contact_s, 0.1)) if contact_s is not None
                else NO_CONTACT_FACT.format(mover=mover))
        q = INSERTION_PROMPT.format(scene=scene, edit=edit_words, fact=fact)
    else:
        q = REMOVAL_PROMPT.format(scene=scene, edit=edit_words)
    return keep_prediction(vlm.ask(ims, q))
