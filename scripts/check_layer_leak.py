"""Which round-5 review cases had a scene object baked into the obstacle layer (median layer vs t_e+1 difference layer)?"""
import json, sys
from pathlib import Path
import numpy as np, cv2, imageio.v3 as iio
sys.path.insert(0, "/path/to/project/scripts"); sys.path.insert(0, "/path/to/project/src")
import build_review_r5 as B
import oracle_sprites as O
R = Path("/path/to/project")
key = json.load(open(R / "runs/review_r5/key.json"))
ans = json.load(open(R / "runs/review_r5/review_r5_answers.json"))["answers"]
leak = {}
for pid in key:
    split, case = pid.split("_", 1)
    d = R / "data/trk_render" / split / case
    g = np.load(d / "gt.npz"); t_e, T = int(g["t_e"]), 96
    src = np.stack([cv2.resize(f, (B.W, B.H), interpolation=cv2.INTER_CUBIC) for f in list(iio.imiter(d / "source.mp4"))[:T]])
    tgt = np.stack([cv2.resize(f, (B.W, B.H), interpolation=cv2.INTER_CUBIC) for f in list(iio.imiter(d / "target.mp4"))[:T]])
    raw = O.tracks(d / "source_tracks.npz")
    cover = np.zeros(src.shape[:3], bool)
    for n, tr in raw.items():
        for j in range(T):
            if tr["area"][j] > 0:
                cover[j] |= cv2.dilate(O.full(tr["mask"][j], B.W, B.H).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
    plate = O.clean_plate(src, cover)
    tc = np.zeros(src.shape[:3], bool)
    for n, tr in O.tracks(d / "target_tracks.npz").items():
        if n == "ins": continue
        for j in range(min(T, len(tr["area"]))):
            if tr["area"][j] > 0:
                tc[j] |= cv2.dilate(O.full(tr["mask"][j], B.W, B.H).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    discs = [tuple(map(float, x)) for x in g["discs"]]
    m_old, p_old = B.obstacle_layer_median(tgt, tc, plate, discs, t_e)
    m_new, p_new = B.obstacle_layer(src, tgt, discs, t_e)
    extra = 0 if m_old is None else int((m_old & ~cv2.dilate((m_new if m_new is not None else np.zeros_like(m_old)).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).sum())
    # baked object: layer pixels that belong to a tracked scene object in the target at some frame after t_e
    obj_px = np.zeros((B.H, B.W), bool)
    for n, tr in O.tracks(d / "target_tracks.npz").items():
        if n == "ins": continue
        for j in range(t_e, min(T, len(tr["area"]))):
            if tr["area"][j] > 0:
                obj_px |= O.full(tr["mask"][j], B.W, B.H)
    baked = 0 if m_old is None else int((m_old & obj_px & ~(m_new if m_new is not None else np.zeros_like(m_old))).sum())
    baked_new = 0 if m_new is None else int((m_new & obj_px).sum())
    leak[pid] = baked
    print(pid, "old layer px", 0 if m_old is None else int(m_old.sum()), "new", 0 if m_new is None else int(m_new.sum()), "baked px old", baked, "new", baked_new, "| note:", ans.get(pid, {}).get("note", ""), flush=True)
json.dump(leak, open(R / "runs/review_r5/layer_leak.json", "w"), indent=1)
