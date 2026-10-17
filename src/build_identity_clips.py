"""Identity pairs from real footage: cond = target = source = a real clip (no intervention).

They teach the editor to copy the reactive stream faithfully (appearance preservation) on real scenes,
countering drift toward the synthetic render palette. Sources (research-only licences, never test data):
  CO3D frame sequences   /path/to/datasets/atlas_real/co3d_small_extracted/<cat>/<seq>/images
  TAP-Vid DAVIS videos    /path/to/datasets/atlas_real/tapvid/tapvid_davis/tapvid_davis.pkl
Each clip: 49 frames, centre-cropped to 480:272 and resized, t_e drawn at random (mask = frames >= t_e).
Same .npz layout as gen_insert_pairs.py with kind = "identity".
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np

T, W, H = 49, 480, 272
CO3D = Path("/path/to/datasets/atlas_real/co3d_small_extracted")
DAVIS = Path("/path/to/datasets/atlas_real/tapvid/tapvid_davis/tapvid_davis.pkl")


def fit(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    target = W / H
    if w / h > target:
        nw = int(h * target); x0 = (w - nw) // 2; frame = frame[:, x0:x0 + nw]
    else:
        nh = int(w / target); y0 = (h - nh) // 2; frame = frame[y0:y0 + nh]
    return cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)


def save(out: Path, idx: int, frames: np.ndarray, source: str, rng) -> None:
    t_e = 0 if rng.random() < 0.4 else int(rng.integers(4, 17))
    meta = {"idx": idx, "kind": "identity", "t_e": t_e, "source": source, "fps": 12, "size": [W, H], "frames": T}
    np.savez_compressed(out / f"pair_{idx:05d}.npz", source=frames, target=frames, cond=frames, t_e=np.int32(t_e),
                        insert_mask=np.zeros((H, W), bool), src_traj=np.zeros((T, 0, 3), np.float32),
                        tgt_traj=np.zeros((T, 0, 3), np.float32),
                        meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--overlap", action="store_true", help="half-overlapping windows (about 2x clips, v3)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    idx, rows = a.start, []
    for seq in sorted(p for p in CO3D.glob("*/*") if p.is_dir()):
        imgs = sorted((seq / "images").glob("*.jpg"))
        stride = 2  # ~200 frames -> windows of 49 frames at stride 2 (~98 source frames each)
        for s0 in range(0, len(imgs) - stride * (T - 1), stride * T // (2 if a.overlap else 1)):
            frames = np.stack([fit(cv2.imread(str(imgs[s0 + stride * i]))[..., ::-1]) for i in range(T)])
            save(a.out, idx, frames, f"co3d/{seq.parent.name}/{seq.name}@{s0}", rng)
            rows.append({"idx": idx, "source": f"co3d/{seq.parent.name}/{seq.name}@{s0}"}); idx += 1
    if DAVIS.exists():
        with open(DAVIS, "rb") as f:
            davis = pickle.load(f)
        for name, item in sorted(davis.items()):
            video = np.asarray(item["video"])
            if video.shape[0] < T:
                continue
            for s0 in range(0, video.shape[0] - T + 1, T // (2 if a.overlap else 1)):
                frames = np.stack([fit(np.ascontiguousarray(video[s0 + i])) for i in range(T)])
                save(a.out, idx, frames, f"davis/{name}@{s0}", rng)
                rows.append({"idx": idx, "source": f"davis/{name}@{s0}"}); idx += 1
    (a.out / "index_identity.json").write_text(json.dumps(rows, indent=0))
    print(f"{len(rows)} identity clips -> {a.out}")


if __name__ == "__main__":
    main()
