"""Round 22: reverse pairs from Physics 101 (MIT, BMVC 2016; top view Camera_2, 1080p 30 fps, uniform table).

A slider comes down the ramp and hits a resting target (green cardbox / styrofoam). As in gen_reverse_pairs.py:
  source = target erased (plate = frame 0 with the target inpainted; the table is uniform paper), the slider continuing
           past the contact on its extrapolated path (sprite from the last pre-contact frame, linear deceleration);
  cond   = source with the target pasted at its rest position from t_e on;
  target = source before t_e, the filmed frames from t_e on (the real consequence).
Frames are cropped to 1280x720 around the target, resized to 480x272, padded to 49 with the last frame.
Clips: data/phys101/events_cam2.json entries with moved = True (scripts/p101_events.py).
usage: p101_pairs.py OUT_DIR [--max N]"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

R = Path("/path/to/project/data/phys101/phys101/scenarios")
W, H, T, CW, CH = 480, 272, 49, 1280, 720


def read(f):
    cap, fr = cv2.VideoCapture(str(f)), []
    while True:
        ok, x = cap.read()
        if not ok:
            return fr
        fr.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))


def comps(mask, min_area=6):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [(lab == k, st[k], cen[k]) for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_area]


def target_blob(cs, w, h, amin, amax):
    """The resting target: not touching the frame border, plausible size, nearest to the ramp (smallest x)."""
    ok = [c for c in cs if c[1][0] > 1 and c[1][1] > 1 and c[1][0] + c[1][2] < w - 1 and c[1][1] + c[1][3] < h - 1
          and amin <= c[1][cv2.CC_STAT_AREA] <= amax]
    return min(ok, key=lambda c: c[2][0]) if ok else None


def one(args):
    rel, out = args
    full = read(R / rel)
    if len(full) < 10:
        return None
    g = cv2.resize(full[0], (192, 108)).astype(np.float32).mean(-1)
    if g[:, -30:].mean() > g[:, :30].mean():  # ramp (bright) on the right (multi): mirror so it is on the left
        full = [np.ascontiguousarray(x[:, ::-1]) for x in full]
    # target in full-res frame 0: largest blob on the table (right of the ramp edge) differing from the table colour
    f0 = cv2.resize(full[0], (960, 540), interpolation=cv2.INTER_AREA).astype(np.int16)
    edge = int(np.argmin(f0.mean((0, 2))[:320])) + 12
    tab = np.median(f0[:, edge + 20:].reshape(-1, 3), 0)
    t0 = np.abs(f0 - tab).max(-1) > 40
    t0[:, :edge] = False
    tb = target_blob(comps(cv2.morphologyEx(t0.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), 50), 960, 540, 300, 20000)
    if tb is None:
        return None
    cx, cy = tb[2] * 2  # full-res centre
    x0 = int(np.clip(cx - CW * 0.55, 0, 1920 - CW))  # leave more room on the right (where the target is pushed)
    y0 = int(np.clip(cy - CH / 2, 0, 1080 - CH))
    v = np.stack([cv2.resize(x[y0:y0 + CH, x0:x0 + CW], (W, H), interpolation=cv2.INTER_AREA) for x in full]).astype(np.int16)
    n = len(v)
    col = v[0].mean((0, 2))
    edge = int(np.argmin(col[: W // 2])) + 2  # ramp / table boundary (dark line) in the crop
    # target mask at rest
    tab = np.median(v[0][:, edge + 8:].reshape(-1, 3), 0)
    tm = np.abs(v[0] - tab).max(-1) > 40
    tm[:, : edge + 2] = False
    tb = target_blob(comps(cv2.morphologyEx(tm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), 20), W, H, 60, 6000)
    if tb is None:
        return None
    box = tb[0]
    boxd = cv2.dilate(box.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)  # target + its shadow / soft edge
    near = cv2.dilate(box.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)  # contact zone
    # plates: table = frame 0 with the target inpainted; ramp side = temporal median (hand and slider pass through)
    p0 = cv2.inpaint(v[0].astype(np.uint8), boxd.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.int16)
    plate = np.median(v, 0).astype(np.int16)
    plate[:, edge:] = p0[:, edge:]
    fg = np.abs(v - plate).max(-1) > 22
    fg = np.stack([cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) for x in fg]).astype(bool)
    # slider per frame: largest blob not touching the left border (the hand) and outside the target before contact
    sl, tc = [None] * n, None
    for t in range(n):
        m = fg[t] & ~boxd & (np.abs(v[t] - v[0]).max(-1) > 30)  # moving w.r.t. frame 0 (drops static shadows)
        cs = [c for c in comps(m, 8) if c[1][cv2.CC_STAT_LEFT] > 2]
        if not cs:
            continue
        s = max(cs, key=lambda c: c[1][cv2.CC_STAT_AREA])
        sl[t] = s
        if tc is None and (cv2.dilate(s[0].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & near).sum() > 2:
            tc = t
            break
    if tc is None or tc < 3:
        return None
    pre = [t for t in range(max(0, tc - 6), tc) if sl[t] is not None]
    if len(pre) < 2:
        return None
    cen = np.array([sl[t][2] for t in pre])
    vel = (cen[-1] - cen[0]) / (pre[-1] - pre[0])
    if np.hypot(*vel) < 0.5:
        return None
    # sprite = slider at the last pre-contact frame
    ts = pre[-1]
    sm = sl[ts][0]
    ys, xs = np.nonzero(sm)
    by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    spr, spm = v[ts][by0:by1, bx0:bx1], sm[by0:by1, bx0:bx1]
    dec = np.hypot(*vel) / 12.0  # stops 12 frames after the contact
    src = v.copy()
    for t in range(tc):  # target erased while it rests
        bgpx = ~fg[t] & ~boxd; bgpx[:, : edge + 4] = False
        off = np.median((v[t] - plate)[bgpx], 0) if bgpx.sum() > 100 else 0
        src[t][boxd] = np.clip(plate[boxd] + off, 0, 255)
    pos, sp = cen[-1].astype(float), np.hypot(*vel)
    dirn = vel / sp
    for t in range(ts + 1, n):
        fr = src[t]
        bgpx = ~fg[t]; bgpx[:, : edge + 4] = False
        off = np.median((v[t] - plate)[bgpx], 0) if bgpx.sum() > 100 else 0  # exposure drift w.r.t. the plate
        er = fg[t].copy()
        er[:, :2] = False
        for c in comps(fg[t], 1):  # keep the hand (touches the left border)
            if c[1][cv2.CC_STAT_LEFT] <= 2:
                er &= ~c[0]
        er = cv2.dilate(er.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) | boxd
        fr[er] = np.clip(plate[er] + off, 0, 255)
        sp = max(sp - dec, 0.0)
        pos = pos + dirn * sp
        oy, ox = int(round(pos[1] - (cen[-1][1] - by0))), int(round(pos[0] - (cen[-1][0] - bx0)))
        hh, ww = spm.shape
        ya, xa, yb, xb = max(oy, 0), max(ox, 0), min(oy + hh, H), min(ox + ww, W)
        if ya < yb and xa < xb:
            m = spm[ya - oy: yb - oy, xa - ox: xb - ox]
            fr[ya:yb, xa:xb][m] = spr[ya - oy: yb - oy, xa - ox: xb - ox][m]
    te = max(1, tc - 6)
    cond = src.copy()
    cond[te:][:, boxd] = v[0][boxd]  # the target with its shadow
    tgt = np.concatenate([src[:te], v[te:]])
    s0 = max(0, min(te - 8, n - T))  # long (slow) clips: a T-frame window starting shortly before the insertion
    te, tc = te - s0, tc - s0
    pad = lambda x: np.concatenate([x[s0:], np.repeat(x[-1:], max(0, T - (n - s0)), 0)])[:T].astype(np.uint8)
    name = "pair_p101_" + rel.replace("/Camera_2.mp4", "").replace("/", "_")
    meta = {"clip": rel, "kind": "p101_reverse", "t_contact_src": int(tc), "fps": 30, "crop": [x0, y0, CW, CH], "mirrored": bool(g[:, -30:].mean() > g[:, :30].mean()),
            "slider": rel.split("/")[1], "setting": rel.split("/")[2], "licence": "Physics 101 (MIT CSAIL) research release, no explicit licence"}
    np.savez_compressed(Path(out) / f"{name}.npz", source=pad(src), cond=pad(cond), target=pad(tgt), t_e=np.int32(te),
                        insert_mask=box, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ev = json.load(open("/path/to/project/data/phys101/events_cam2.json"))
    rels = [e["f"] for e in ev if e.get("moved")]
    if a.max:
        rels = rels[: a.max]
    with Pool(16) as p:
        res = p.map(one, [(r, str(a.out)) for r in rels], chunksize=4)
    print("clips", len(rels), "pairs", sum(r is not None for r in res))


if __name__ == "__main__":
    main()
