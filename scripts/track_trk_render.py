"""Track TRK-Render videos with the PCVE harness tracker (GroundingDINO boxes replaced by known seed boxes).

Source video: every scene object seeded on frame 0 with a box around its projected GT position (render scale),
text by object kind. Target video: the same objects on frame 0 plus the inserted object on t_e (box around its
discs). Writes source_tracks.npz / target_tracks.npz per case in the harness cache format (uv in 640x360
pixels). Run in the PCVE eval environment (scripts/slurm/track_trk_render.sbatch).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/path/to/project")
sys.path.insert(0, str(ROOT / "third_party/PCVE-RigidBench/eval"))
import metrics.grounded_sam2_tracker as G  # noqa: E402

TEXT = {"sphere": "ball", "disc": "puck", "cube": "cube"}
INS_TEXT = {"ball": "ball", "disc": "puck", "box": "cube", "block": "cube", "post": "puck", "plank": "plank", "stroke": "plank"}
SCALE = 0.5  # gt is in the 1280x720 frame, renders are 640x360


def run(tracker, video, boxes, texts, anchors):
    orig = tracker._detect
    tracker._detect = lambda frame, text, _b=boxes: (np.array([_b[text]]) if text in _b else orig(frame, text))
    prompts = {n: {"text": n, "anchor_frame": anchors[n], "hint_uv": ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                   "hint_radius_px": max(b[2] - b[0], b[3] - b[1]) / 2} for n, b in boxes.items()}
    try:
        return tracker.track(video, prompts)
    finally:
        tracker._detect = orig


def save(path, tr):
    np.savez_compressed(path, **{f"{n}__{k}": v for n, d in tr.items() for k, v in d.items() if k in ("uv", "area", "mask")})


def main():
    import imageio.v3 as iio
    split_dirs = [Path(a) for a in sys.argv[1:]]
    tracker = G.GroundedSam2Tracker(sam2_ckpt=str(ROOT / "weights/sam2.1/sam2.1_hiera_large.pt"))
    for sd in split_dirs:
        for d in sorted(sd.glob("case_*")):
            if (d / "target_tracks.npz").exists() or not (d / "meta.json").exists():
                continue
            g = np.load(d / "gt.npz")
            meta = json.loads((d / "meta.json").read_text())
            t_e = int(g["t_e"])
            boxes, anchors = {}, {}
            for i, (uv, r) in enumerate(zip(g["src_uv"][:, 0], g["r_px"])):
                if np.isnan(uv).any():
                    continue
                c, rr = uv * SCALE, max(r * SCALE * 1.3, 4)
                boxes[f"obj{i}"] = np.array([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr], np.float32)
                anchors[f"obj{i}"] = 0
            src = iio.imread(d / "source.mp4", plugin="pyav")
            save(d / "source_tracks.npz", run(tracker, src, boxes, None, anchors))
            discs = g["discs"] * SCALE
            if len(discs):  # ADD: also track the inserted object from t_e (delete/force insert nothing)
                x0, y0 = (discs[:, :2] - discs[:, 2:3]).min(0)
                x1, y1 = (discs[:, :2] + discs[:, 2:3]).max(0)
                boxes["ins"] = np.array([x0, y0, x1, y1], np.float32)
                anchors["ins"] = t_e
            tgt = iio.imread(d / "target.mp4", plugin="pyav")
            save(d / "target_tracks.npz", run(tracker, tgt, boxes, None, anchors))
            print(d.name, meta["kind"], "objects", len(boxes) - 1, flush=True)


if __name__ == "__main__":
    main()
