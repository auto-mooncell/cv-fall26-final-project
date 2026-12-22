"""Open-vocabulary detection (Grounding DINO) and video tracking (SAM 2.1), used for the hit/null rules, the region
fallback, the remover's mask and the hand masks."""
import os
import tempfile

import numpy as np
from PIL import Image

GDINO = "IDEA-Research/grounding-dino-base"


class Detector:
    def __init__(self, model_id=GDINO, device="cuda"):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
        self.device = device

    def __call__(self, frames, text, box_thr=0.30, text_thr=0.25):
        """frames: list of (h, w, 3) uint8; returns per frame a list of (x0, y0, x1, y1, score), best first."""
        import torch
        ims = [Image.fromarray(f) for f in frames]
        inp = self.proc(images=ims, text=[text] * len(ims), return_tensors="pt").to(self.device)
        with torch.inference_mode():
            o = self.model(**inp)
        res = self.proc.post_process_grounded_object_detection(
            o, inp.input_ids, threshold=box_thr, text_threshold=text_thr, target_sizes=[f.shape[:2] for f in frames])
        out = []
        for r in res:
            b = sorted(zip(r["boxes"].tolist(), r["scores"].tolist()), key=lambda x: -x[1])
            out.append([(*bb, s) for bb, s in b])
        return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


class Tracker:
    """SAM 2.1 video predictor: one box on one frame, propagated forward and backward over the whole clip."""

    def __init__(self, cfg="configs/sam2.1/sam2.1_hiera_l.yaml", ckpt="checkpoints/sam2.1_hiera_large.pt", device="cuda"):
        from sam2.build_sam import build_sam2_video_predictor
        self.pred = build_sam2_video_predictor(cfg, ckpt, device=device)

    def __call__(self, video, frame_idx, box):
        """video: (T, h, w, 3) uint8; returns (T, h, w) bool."""
        import torch
        T, h, w = video.shape[:3]
        masks = np.zeros((T, h, w), bool)
        with tempfile.TemporaryDirectory() as d:
            for k, f in enumerate(video):
                Image.fromarray(f).save(os.path.join(d, f"{k:05d}.jpg"), quality=95)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = self.pred.init_state(video_path=d)
                self.pred.add_new_points_or_box(st, frame_idx=frame_idx, obj_id=1, box=np.asarray(box[:4], np.float32))
                for rev in (False, True):
                    for k, _, logits in self.pred.propagate_in_video(st, start_frame_idx=frame_idx, reverse=rev):
                        masks[k] = (logits[0, 0] > 0).cpu().numpy()
                self.pred.reset_state(st)
        return masks


def track_mover(detector, tracker, video, mover_text, removed_box, t_e=11):
    """The mover is named when the edit is written: detected on frame t_e (boxes overlapping the removed object's box
    are excluded) and tracked through the clip. Returns (T, h, w) bool or None if nothing was detected."""
    text = mover_text.strip().lower()
    text = text if text.endswith(".") else text + "."      # Grounding DINO expects lower-case phrases ending in "."
    dets = [b for b in detector([video[t_e]], text)[0] if iou(b, removed_box) < 0.3]
    if not dets:
        return None
    return tracker(video, t_e, dets[0])
