"""Scene geometry (src/scene_geometry.py, round 18) of the 20 PCVE-RigidBench source clips, for the next predictor version
(round 60 showed flat image-plane physics fails where bodies fall, tumble or hit static obstacles). Same procedure as
scripts/scene_probe.py: clean plate of the source clip (tracked bodies covered), SAM2 point prompts at the bodies' ground
points -> label map {0 unknown, 1 support, 2 obstacle, 3 drop} + secondary supports. Source tracks only (no edited video).
  -> runs/r60/scene_geo/<scene>.npz (lab, comps, ground) and <scene>.jpg (overlay: green support, red obstacle, blue drop)
Run with the PCVE eval env (SAM2 in cache/pcve_eval_site). Not used by round 60 (its predictor is frozen)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "src"))
sys.path.insert(0, str(R / "scripts"))
import oracle_sprites as O  # noqa: E402
import scene_geometry as SG  # noqa: E402
import tracks as TR  # noqa: E402
from scene_probe import plate_of, track_list  # noqa: E402

BM = R / "data/benchmarks/PCVE-RigidBench-full"
OUT = R / "runs/r60/scene_geo"


def read(p):
    cap, fr = cv2.VideoCapture(str(p)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return np.stack(fr)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = json.load(open(BM / "benchmark_manifest.json"))["edits"]
    src = {}
    for e in m:
        src.setdefault(e["scene"], (e["source_case_id"], e["source_video"]))
    for sc, (sid, sv) in sorted(src.items()):
        if (OUT / f"{sc}.npz").exists():
            continue
        c = sorted(O.CACHE.glob(f"{sc}__SRC__{sid}__*.v2.npz"), key=lambda f: -len({k.split("__")[0] for k in np.load(f).files}))
        if not c:
            print(sc, "no source tracks", flush=True)
            continue
        raw = TR.dedupe(O.tracks(c[0]))
        raw = {n: d for n, d in raw.items() if (d["area"] > 0).sum() >= 10}
        video = read(BM / sv)
        H, W = video.shape[1:3]
        plate = plate_of(video, raw)
        trk = track_list(raw)
        excl = np.zeros((H, W), bool)
        for d in raw.values():
            t0 = int(np.argmax(d["area"] > 0))
            excl |= cv2.dilate(O.full(d["mask"][t0], W, H).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        lab, comps = SG.extract(plate, trk, excl)
        gp = np.concatenate(SG._ground(trk) + [np.zeros((0, 2), np.float32)])
        np.savez_compressed(OUT / f"{sc}.npz", lab=lab, comps=np.array(comps, bool).reshape(-1, H, W), ground=gp)
        ov = SG.overlay(plate, lab, gp)
        cv2.imwrite(str(OUT / f"{sc}.jpg"), cv2.cvtColor(cv2.resize(ov, (W // 2, H // 2)), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(sc, {k: round(float((lab == k).mean()), 3) for k in (1, 2, 3)}, "secondary supports", len(comps), flush=True)


if __name__ == "__main__":
    main()
