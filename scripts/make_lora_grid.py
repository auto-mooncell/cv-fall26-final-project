"""Rows: source / GT edited / paste_only / VACE zero-shot (paste) / VACE+LoRA (paste), 4 time points."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

root = Path("/path/to/project/runs/pcve_eval_root")
manifest = json.loads((root / "benchmark_manifest.json").read_text())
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


for case in sys.argv[1:]:
    e = next(x for x in manifest["edits"] if x["case_id"] == case)
    pred = lambda b: root / "predictions" / b / "videos" / e["scene"] / f"{case}.mp4"
    rows = {"source": root / e["source_video"], "GT edited": root / e["edited_video"], "paste only": pred("paste_only"),
            "VACE zero-shot": pred("vace13b_paste"), "VACE + LoRA": pred("vace13b_lora")}
    grid = []
    for name, p in rows.items():
        row = np.hstack(frames(p))
        cv2.putText(row, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        grid.append(row)
    out = f"/path/to/tmp/review/lora_{case}.jpg"
    cv2.imwrite(out, np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out)
