"""Round 22: contact sheets of DROID push-type episodes (ext1 camera, 8 frames each, 6 episodes per sheet) for inspection."""
import json, sys
from pathlib import Path
import cv2, numpy as np
D = Path("/path/to/project/data/droid")
out = Path("/path/to/project/runs/side/droid"); out.mkdir(parents=True, exist_ok=True)
cand = {h["rel"]: h["text"] for h in json.load(open(D / "meta/push_candidates.json"))}
eps = [p.parent for p in sorted((D / "raw").glob("*/*/*/*/.done"))]
rows, sheet, info = [], 0, []
for e in eps:
    rel = str(e.relative_to(D / "raw"))
    m = json.load(open(e / "metadata.json"))
    cap = cv2.VideoCapture(str(e / f"ext_{m['ext1_cam_serial']}.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); W, H = int(cap.get(3)), int(cap.get(4))
    fr = []
    for t in np.linspace(0, n - 1, 8).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, t); ok, f = cap.read()
        fr.append(cv2.resize(f, (240, 135)) if ok else np.zeros((135, 240, 3), np.uint8))
    row = np.concatenate(fr, 1)
    lab = np.zeros((18, row.shape[1], 3), np.uint8)
    cv2.putText(lab, f"{len(info)} {W}x{H} n{n} " + cand.get(rel, "")[:120], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    rows.append(np.concatenate([lab, row], 0)); info.append({"i": len(info), "rel": rel, "text": cand.get(rel, ""), "W": W, "H": H, "n": n})
    if len(rows) == 6:
        cv2.imwrite(str(out / f"sheet_{sheet:02d}.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 80]); rows, sheet = [], sheet + 1
if rows:
    cv2.imwrite(str(out / f"sheet_{sheet:02d}.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 80])
json.dump(info, open(out / "index.json", "w"), indent=0)
print(len(info), "episodes", sheet + 1, "sheets")
