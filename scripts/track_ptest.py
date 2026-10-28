"""Round 21: SAM2.1 tracks for the Perception Test launch clips (data/real_ptest, scripts/ptest_build.py).

Seeded at segment frame 0 with the dataset's own annotation boxes (launched object = moving_0, candidate blockers =
static_i; no text detection, no reseeding), propagated with the PCVE harness tracker, written in the harness cache
format to data/real_ptest/tracks_v3/<id>.npz so `oracle_sprites.tracks` / `tracks.dedupe` read it unchanged.
Run in the PCVE eval environment (as scripts/slurm/track_real_clips.sbatch).  usage: track_ptest.py SHARD NSHARDS
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/path/to/project")
HARNESS = ROOT / "third_party/PCVE-RigidBench/eval"
REAL = ROOT / "data/real_ptest"
sys.path.insert(0, str(HARNESS))
import metrics.grounded_sam2_tracker as G  # noqa: E402


def main():
    import imageio.v3 as iio
    shard, nsh = int(sys.argv[1]), int(sys.argv[2])
    out_dir = REAL / "tracks_v3"
    out_dir.mkdir(exist_ok=True)
    tracker = G.GroundedSam2Tracker(sam2_ckpt=str(ROOT / "weights/sam2.1/sam2.1_hiera_large.pt"))
    clips = json.loads((REAL / "manifest.json").read_text())["clips"][shard::nsh]
    for c in clips:
        dst = out_dir / f"{c['id']}.npz"
        if dst.exists():
            continue
        video = iio.imread(str(REAL / c["clip"]), plugin="pyav")
        boxes = {s["name"]: np.array(s["box"], np.float32) for s in c["seeds"]}
        tracker._detect = lambda frame, text, _b=boxes: np.array([_b[text]]) if text in _b else np.zeros((0, 4), np.float32)
        prompts = {n: {"text": n, "anchor_frame": 0, "hint_uv": ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                       "hint_radius_px": max(b[2] - b[0], b[3] - b[1]) / 2, "reseed": False} for n, b in boxes.items()}
        tr = tracker.track(video, prompts)
        tmp = out_dir / f"tmp_{c['id']}.npz"
        np.savez_compressed(tmp, **{f"{n}__{k}": v for n, d in tr.items() for k, v in d.items() if k in ("uv", "area", "mask")})
        tmp.rename(dst)
        print(c["id"], len(video), {n: int((d["area"] > 0).sum()) for n, d in tr.items()}, flush=True)


if __name__ == "__main__":
    main()
