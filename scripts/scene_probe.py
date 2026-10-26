"""Round 18 probe: scene geometry (src/scene_geometry.py) of the real review clips -> runs/scene_geo/<clip>.npz
(label map at clip resolution) and an overlay jpg (green support, red obstacle, blue drop, yellow ground points)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/path/to/project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pcve_paste as E  # noqa: E402
import oracle_sprites as O  # noqa: E402
import scene_geometry as SG  # noqa: E402
import tracks as TR  # noqa: E402

REAL = ROOT / os.environ.get("CR_REAL", "data/real_eval")  # round 19: real_eval_v2
OUT = ROOT / os.environ.get("CR_SCENE_DIR", "runs/scene_geo")


def clip_inputs(cid: str):
    raw = TR.dedupe(O.tracks(REAL / os.environ.get("CR_TRACKS", "tracks") / f"{cid}.npz"))
    if os.environ.get("CR_PARTS") == "1":
        raw = TR.drop_parts(raw)
    raw = {n: d for n, d in raw.items() if (d["area"] > 0).sum() >= 10}
    raw = dict(sorted(raw.items(), key=lambda kv: -(kv[1]["area"] > 0).sum())[:6])
    return raw


def track_list(raw: dict) -> list:
    out = []
    for n, d in raw.items():
        uv = d["uv"].astype(np.float32).copy()
        uv[d["area"] <= 0] = np.nan
        out.append((uv, TR._radius(d["area"])))  # area is stored at clip resolution
    return out


def plate_of(video: np.ndarray, raw: dict) -> np.ndarray:
    T, H, W, _ = video.shape
    cover = np.zeros((T, H, W), bool)
    for d in raw.values():
        for t in range(T):
            if d["area"][t] > 0:
                cover[t] |= cv2.dilate(O.full(d["mask"][t], W, H).astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
    return O.clean_plate(video, cover)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = sorted({p.split("__")[0] for p in sys.argv[1:]})
    m = json.loads((REAL / "manifest.json").read_text())
    clips = {c["id"]: c for c in (m["clips"] if isinstance(m, dict) else m)}
    for cid in ids:
        raw = clip_inputs(cid)
        if not raw:  # no track of >= 10 frames: nothing to simulate in this clip
            print(cid, "skipped: no usable track", flush=True)
            continue
        video = E.read(REAL / clips[cid]["clip"])
        H, W = video.shape[1:3]
        plate = plate_of(video, raw)
        trk = track_list(raw)
        excl = np.zeros((H, W), bool)
        for d in raw.values():
            t0 = int(np.argmax(d["area"] > 0))
            excl |= cv2.dilate(O.full(d["mask"][t0], W, H).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        lab, comps = SG.extract(plate, trk, excl)
        gp = np.concatenate(SG._ground(trk) + [np.zeros((0, 2), np.float32)])
        np.savez_compressed(OUT / f"{cid}.npz", lab=lab, comps=np.array(comps, bool).reshape(-1, H, W), plate=plate, ground=gp)
        ov = SG.overlay(plate, lab, gp)
        cv2.imwrite(str(OUT / f"{cid}.jpg"), cv2.cvtColor(cv2.resize(ov, (W // 2, H // 2)), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(cid, {k: int((lab == k).sum()) for k in (1, 2, 3)}, "secondary supports", len(comps), flush=True)


if __name__ == "__main__":
    main()
