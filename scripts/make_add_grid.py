"""Side-by-side frames for ADD cases: source, GT edited, VACE-1.3B, Wan2.2 first-frame (rows) x 4 times (cols)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

root = Path("/path/to/project/runs/pcve_eval_root")
manifest = json.loads((root / "benchmark_manifest.json").read_text())
cases = sys.argv[1:] or ["edit_add_ball_midway", "edit_add_stone_before_red"]
W, H = 320, 180


def frames(path, fracs=(0.0, 0.35, 0.65, 0.98)):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for f in fracs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f * (n - 1)))
        ok, img = cap.read()
        out.append(cv2.resize(img, (W, H)) if ok else np.zeros((H, W, 3), np.uint8))
    return out


for case in cases:
    e = next(x for x in manifest["edits"] if x["case_id"] == case)
    rows = {
        "source": root / e["source_video"],
        "GT edited": root / e["edited_video"],
        "VACE-1.3B": root / "predictions/vace_1p3b/videos" / e["scene"] / f"{case}.mp4",
        "Wan2.2 1st-frame": root / "predictions/wan2_ti2v_5b/videos" / e["scene"] / f"{case}.mp4",
    }
    grid = []
    for name, p in rows.items():
        row = np.hstack(frames(p))
        cv2.putText(row, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        grid.append(row)
    img = np.vstack(grid)
    cv2.putText(img, e["prompts"]["quantitative"]["en"][:110], (8, img.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    out = Path(f"/path/to/tmp/review/grid_{case}.jpg")
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out)
