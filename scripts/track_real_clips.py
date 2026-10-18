"""Object tracks for the real-video eval set with the PCVE harness tracker (GroundingDINO + SAM2.1).

Per clip: GroundingDINO on frame max(0, min t_e - 4) for each category text; every box (after NMS, size and
count limits) seeds one SAM2 object, assigned by its own centre as hint. Output per clip
data/real_eval/tracks/<id>.npz in the harness cache format ({name}__uv, __area, __mask at 640x360 packed),
so `tracks.dedupe` and `oracle_sprites.tracks` read it unchanged. Domino clips (toppling) are skipped.
Run with the PCVE eval environment (see scripts/slurm/track_real_clips.sbatch).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/path/to/project")
HARNESS = ROOT / "third_party/PCVE-RigidBench/eval"
REAL = ROOT / "data/real_eval"
sys.path.insert(0, str(HARNESS))
import metrics.grounded_sam2_tracker as G  # noqa: E402

TEXTS = {"carom": ["billiard ball"], "duck": ["ball", "rubber duck"]}


def texts_for(clip):
    if clip["id"].startswith("wc_carom"):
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


def main():
    import imageio.v3 as iio
    tracker = G.GroundedSam2Tracker(sam2_ckpt=str(ROOT / "weights/sam2.1/sam2.1_hiera_large.pt"))
    m = json.loads((REAL / "manifest.json").read_text())
    clips = m["clips"] if isinstance(m, dict) else m
    out_dir = REAL / "tracks"
    out_dir.mkdir(exist_ok=True)
    log = []
    for c in clips:
        if c.get("category", "").startswith("domino") or "domino" in c["id"]:
            continue
        video = iio.imread(str(REAL / c["clip"]), plugin="pyav")
        T, H, W = video.shape[:3]
        anchor = max(0, min(i["t_e"] for i in c["interventions"]) - 4)
        prompts = {}
        for text in texts_for(c):
            boxes = [b for b in tracker._detect(video[anchor], text)
                     if (b[2] - b[0]) * (b[3] - b[1]) < 0.15 * W * H]
            for i, b in enumerate(nms(boxes)[:6]):
                prompts[f"{text.replace(' ', '_')}_{i}"] = {"text": text, "anchor_frame": anchor,
                                                           "hint_uv": ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                                                           "hint_radius_px": max(b[2] - b[0], b[3] - b[1]) / 2}
        tr = tracker.track(video, prompts)
        np.savez_compressed(out_dir / f"{c['id']}.npz", **{f"{n}__{k}": v for n, d in tr.items()
                                                            for k, v in d.items() if k in ("uv", "area", "mask")})
        row = {"id": c["id"], "anchor": anchor, "objects": len(prompts),
               "tracked_frames": {n: int((d["area"] > 0).sum()) for n, d in tr.items()}}
        log.append(row)
        print(row, flush=True)
    (out_dir / "tracking_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
