"""Object tracks for the real-video eval set with the PCVE harness tracker (GroundingDINO + SAM2.1).

Per clip, seeds at the first frame in [t_e - 5, t_e + 5] with a moving object off the frame border (v2; v1 seeded with text boxes at t_e - 4 and caught the
launchers at the frame edges and the duck instead of the rolling ball):
  - moving objects: the camera is static, so foreground blobs of |frame - temporal median| at t_e that also
    move between t_e - 2 and t_e + 2 (area 80 px .. 3% of the frame) become boxes;
  - static objects that can be hit (duck, resting balls): GroundingDINO boxes of the category text that do
    not touch the frame border (the launchers do) and are not already covered by a moving box.
Every box seeds one SAM2 object (box centre as hint). Output per clip
data/real_eval/tracks/<id>.npz in the harness cache format ({name}__uv, __area, __mask at 640x360 packed),
so `tracks.dedupe` and `oracle_sprites.tracks` read it unchanged. Domino clips (toppling) are skipped.
Run with the PCVE eval environment (see scripts/slurm/track_real_clips.sbatch).
v3 (round 18, TRACK_V3=1, output data/real_eval/tracks_v3): a motion blob counts as a moving object only if it matches
a text detection of the category (IoU > 0.2) or is ball-shaped (bbox aspect 0.6-1.6) and at most 2.5x the median
detected size; otherwise the anchor moves to a later frame (up to t_e + 12). v2 seeded on the launcher-plus-ball blob
(piq_ball_train_right: SAM2 then followed the launcher and the rolling grey ball was never tracked) and on people /
cues in the billiard clips.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/path/to/project")
HARNESS = ROOT / "third_party/PCVE-RigidBench/eval"
REAL = ROOT / __import__("os").environ.get("CR_REAL", "data/real_eval")  # round 19: real_eval_v2
V3 = __import__("os").environ.get("TRACK_V3") == "1"
sys.path.insert(0, str(HARNESS))
import metrics.grounded_sam2_tracker as G  # noqa: E402

TEXTS = {"carom": ["billiard ball"], "duck": ["ball", "rubber duck"]}


def texts_for(clip):
    if clip["id"].startswith(("wc_carom", "wc_pool", "wc_snooker")):
        return TEXTS["carom"]
    if "duck" in clip["id"]:
        return TEXTS["duck"]
    return ["ball"]


def nms(boxes, iou=0.5):
    keep = []
    for b in boxes:
        ok = True
        for k in keep:
            x0, y0, x1, y1 = max(b[0], k[0]), max(b[1], k[1]), min(b[2], k[2]), min(b[3], k[3])
            inter = max(0, x1 - x0) * max(0, y1 - y0)
            u = (b[2] - b[0]) * (b[3] - b[1]) + (k[2] - k[0]) * (k[3] - k[1]) - inter
            if inter / max(u, 1e-6) > iou:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep


def motion_boxes(video, t, thr=28):
    import cv2
    T = len(video)
    sample = video[np.linspace(0, T - 1, min(T, 40)).astype(int)].astype(np.int16)
    bg = np.median(sample, axis=0)
    fg = (np.abs(video[t].astype(np.int16) - bg).max(-1) > thr).astype(np.uint8)
    mv = (np.abs(video[min(t + 2, T - 1)].astype(np.int16) - video[max(t - 2, 0)].astype(np.int16)).max(-1) > thr)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    H, W = fg.shape
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        box = np.array([x, y, x + w, y + h], np.float32)
        if 80 <= a <= 0.03 * H * W and mv[lab == i].mean() > 0.1 and not touches_border(box, W, H):
            out.append(np.array([x, y, x + w, y + h], np.float32))
    return out


def plausible_mover(b, dets):
    """v3: a motion blob is an object of the clip's category, not a launcher-plus-ball blob or a person / cue."""
    def iou(a, k):
        x0, y0, x1, y1 = max(a[0], k[0]), max(a[1], k[1]), min(a[2], k[2]), min(a[3], k[3])
        inter = max(0, x1 - x0) * max(0, y1 - y0)
        return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (k[2] - k[0]) * (k[3] - k[1]) - inter, 1e-6)
    if any(iou(b, k) > 0.2 for k in dets):
        return True
    w, h = b[2] - b[0], b[3] - b[1]
    if not 0.6 <= w / max(h, 1e-6) <= 1.6:
        return False
    if len(dets):
        med = np.median([(k[2] - k[0]) * (k[3] - k[1]) for k in dets])
        return w * h <= 2.5 * med
    return True


def touches_border(b, W, H, m=4):
    return b[0] <= m or b[1] <= m or b[2] >= W - m or b[3] >= H - m


def main():
    import imageio.v3 as iio
    tracker = G.GroundedSam2Tracker(sam2_ckpt=str(ROOT / "weights/sam2.1/sam2.1_hiera_large.pt"))
    m = json.loads((REAL / "manifest.json").read_text())
    clips = m["clips"] if isinstance(m, dict) else m
    out_dir = REAL / ("tracks_v3" if V3 else "tracks")
    out_dir.mkdir(exist_ok=True)
    log = []
    for c in clips:
        if c.get("category", "").startswith("domino") or "domino" in c["id"]:
            continue
        video = iio.imread(str(REAL / c["clip"]), plugin="pyav")
        T, H, W = video.shape[:3]
        if c["interventions"]:
            t_e0 = min(i["t_e"] for i in c["interventions"])
            lo, hi = max(2, t_e0 - 5), min(T - 3, t_e0 + (12 if V3 else 6))
        else:  # round 19 (real_eval_v2): interventions are placed from the tracks later; seed at the first mover
            lo, hi = 3, T - 3
        anchor, moving = lo, []
        for f in range(lo, hi):  # first frame with a moving, launched object
            moving = nms(motion_boxes(video, f))[:4]
            if V3 and moving:
                moving = [b for b in moving if plausible_mover(b, [d for text in texts_for(c) for d in tracker._detect(video[f], text)])]
            if moving:
                anchor = f
                break
        static = []
        for text in texts_for(c):
            for b in tracker._detect(video[anchor], text):
                if (b[2] - b[0]) * (b[3] - b[1]) < 0.15 * W * H and not touches_border(b, W, H):
                    static.append(b)
        static = [b for b in nms(static) if not any(nms([b, mb])[1:] == [] for mb in moving)][:4]
        boxes = {**{f"moving_{i}": b for i, b in enumerate(moving)}, **{f"static_{i}": b for i, b in enumerate(static)}}
        # feed our boxes through the harness: one pseudo-text per object, _detect answers with that box
        orig = tracker._detect
        tracker._detect = lambda frame, text, _b=boxes: (np.array([_b[text]]) if text in _b else orig(frame, text))
        prompts = {n: {"text": n, "anchor_frame": anchor, "hint_uv": ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                       "hint_radius_px": max(b[2] - b[0], b[3] - b[1]) / 2} for n, b in boxes.items()}
        tr = tracker.track(video, prompts)
        tracker._detect = orig
        np.savez_compressed(out_dir / f"{c['id']}.npz", **{f"{n}__{k}": v for n, d in tr.items()
                                                            for k, v in d.items() if k in ("uv", "area", "mask")})
        row = {"id": c["id"], "anchor": anchor, "objects": len(prompts), "moving": len(moving), "static": len(static),
               "tracked_frames": {n: int((d["area"] > 0).sum()) for n, d in tr.items()}}
        log.append(row)
        print(row, flush=True)
    (out_dir / "tracking_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
