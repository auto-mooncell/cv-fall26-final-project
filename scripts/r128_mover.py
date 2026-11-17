"""Round 128 step 1: track the MOVER of each removal item (the round-73 / 69 items' "mover" text) with the PCVE harness
tracker (GroundingDINO box of the mover text at frame 11, excluding boxes that overlap the removed object's frame-11 box,
then SAM 2.1 over the whole clip). -> runs/r128/mover/<set>_<item>.npz (key__uv / __area / __mask, 640x360 packed, the
harness cache format). Items claimed per file so several copies split the work. Usage (PCVE eval env): r128_mover.py r69 r73"""
import json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path("/path/to/project")
HARNESS = ROOT / "third_party/PCVE-RigidBench/eval"
sys.path.insert(0, str(HARNESS))
import metrics.grounded_sam2_tracker as G  # noqa: E402
OUT = ROOT / "runs/r128/mover"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def items(st):
    base = {"r69": ROOT / "runs/r69/rm", "r73": ROOT / "runs/r73"}[st]
    its = json.load(open(base / "items.json"))
    for it, v in sorted(its.items()):
        if v.get("dropped") or v.get("kind", "remove") != "remove":
            continue
        yield it, v, ROOT / v["src"] / "src.mp4"


def main():
    import imageio.v3 as iio
    OUT.mkdir(parents=True, exist_ok=True)
    tracker = G.GroundedSam2Tracker(sam2_ckpt=str(ROOT / "weights/sam2.1/sam2.1_hiera_large.pt"))
    log = OUT / "log.jsonl"
    for st in sys.argv[1:]:
        for it, v, sp in items(st):
            dst = OUT / f"{st}_{it}.npz"
            claim = Path(str(dst) + ".claim")
            if dst.exists():
                continue
            try:
                os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            video = iio.imread(str(sp), plugin="pyav")
            T, H, W = video.shape[:3]
            box = json.loads(v["box"]) if isinstance(v["box"], str) else v["box"]
            sx, sy = W / 960.0, H / 544.0  # item boxes are in 960x544 frame-11 coordinates
            rb = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
            anchor = 11
            dets = [b for b in tracker._detect(video[anchor], v["mover"]) if iou(b, rb) < 0.3]
            row = {"set": st, "item": it, "mover": v["mover"], "dets": len(dets)}
            if not dets:
                np.savez_compressed(dst, none=np.zeros(1))
                row["tracked"] = 0
            else:
                b = dets[0]
                orig = tracker._detect
                tracker._detect = lambda frame, text, _b=b: (np.array([_b]) if text == "key" else orig(frame, text))
                tr = tracker.track(video, {"key": {"text": "key", "anchor_frame": anchor,
                                                   "hint_uv": ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                                                   "hint_radius_px": max(b[2] - b[0], b[3] - b[1]) / 2}})
                tracker._detect = orig
                np.savez_compressed(dst, **{f"{n}__{k}": d[k] for n, d in tr.items() for k in ("uv", "area", "mask") if k in d})
                row["tracked"] = int((tr["key"]["area"] > 0).sum())
            with open(log, "a") as f:
                f.write(json.dumps(row) + "\n")
            claim.unlink(missing_ok=True)
            print(row, flush=True)


if __name__ == "__main__":
    main()
