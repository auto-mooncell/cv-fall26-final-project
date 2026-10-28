"""Round 22: Physics 101 ramp / multi, top view (Camera_2): does the resting target (cardbox / styrofoam) get hit and move?
Background = per-pixel median of the clip; table region = right of the ramp edge (dark vertical line); blobs by
background subtraction. Target = largest table blob in frame 0; moved = its centroid shifts > 8 px (at 960 px width)."""
import glob, json, sys
from multiprocessing import Pool
import cv2, numpy as np
R = "/path/to/project/data/phys101/phys101/scenarios/"

def one(f):
    cap = cv2.VideoCapture(f); fr = []
    while True:
        ok, x = cap.read()
        if not ok: break
        fr.append(cv2.resize(x, (960, 540), interpolation=cv2.INTER_AREA))
    if len(fr) < 8:
        return None
    v = np.stack(fr).astype(np.int16)
    col = v[0].mean((0, 2))  # ramp edge: darkest column in the left third
    edge = int(np.argmin(col[:320])) + 12
    bg = np.median(v, 0)
    fg = (np.abs(v - bg).max(-1) > 35)
    fg[:, :, :edge] = False
    m0 = (np.abs(v[0] - np.median(v[[0, -1]], 0)).max(-1) > 0)  # unused
    # target in frame 0: compare frame 0 with the table colour (mode of the table region)
    tab = np.median(v[0][:, edge + 20:].reshape(-1, 3), 0)
    t0 = (np.abs(v[0] - tab).max(-1) > 40); t0[:, :edge] = False
    t0 = cv2.morphologyEx(t0.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(t0)
    if n < 2:
        return {"f": f, "n": len(fr), "target": False}
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); c0 = cen[k]
    tl = np.median(v[-1][:, edge + 20:].reshape(-1, 3), 0)
    t1 = (np.abs(v[-1] - tl).max(-1) > 40); t1[:, :edge] = False
    t1 = cv2.morphologyEx(t1.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # the target at the end: the component overlapping / nearest to c0 with similar area
    n1, l1, s1, c1 = cv2.connectedComponentsWithStats(t1)
    if n1 < 2:
        return {"f": f, "n": len(fr), "target": True, "moved": None}
    cand = [j for j in range(1, n1) if 0.5 < s1[j, cv2.CC_STAT_AREA] / st[k, cv2.CC_STAT_AREA] < 2.0]
    if not cand:
        return {"f": f, "n": len(fr), "target": True, "moved": None}
    d = min(float(np.hypot(*(c1[j] - c0))) for j in cand)
    return {"f": f[len(R):], "n": len(fr), "target": True, "area": int(st[k, cv2.CC_STAT_AREA]), "shift": round(d, 1), "moved": d > 8}

if __name__ == "__main__":
    fs = sorted(glob.glob(R + "ramp/*/*/*/Camera_2.mp4") + glob.glob(R + "multi/*/*/*/Camera_2.mp4"))
    with Pool(16) as p:
        rows = [r for r in p.map(one, fs, chunksize=8) if r]
    json.dump(rows, open("/path/to/project/data/phys101/events_cam2.json", "w"), indent=0)
    for sc in ("ramp", "multi"):
        rr = [r for r in rows if r["f"].startswith(sc)]
        mv = [r for r in rr if r.get("moved")]
        print(sc, "clips", len(rr), "target found", sum(r["target"] for r in rr), "moved", len(mv),
              "frames median", int(np.median([r["n"] for r in rr])), "moved-clip frames median", int(np.median([r["n"] for r in mv])) if mv else 0)
