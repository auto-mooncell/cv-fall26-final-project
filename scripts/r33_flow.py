"""Round 33 M1: measured-motion paragraph per set-H item from optical flow (torchvision RAFT-large, fixed camera).
Two windows, both ending at the switch frame (source frame 89, 30 fps), frames decoded at 480x272:
  short = the last 0.5 s (pairs every 3 source frames), long = the 3 s prefix (pairs every 9 frames).
The per-pair flows of a window are summed (net displacement; fine for the small motions here). Pixels whose net
displacement exceeds a threshold form moving regions (connected components, area >= 0.3 % of the image). For each of the
largest 4 regions: position words, direction, speed, and a rotation test (mean tangential vs mean translational motion
about the region centroid). Text -> runs/r33/flow_text.json; masks and numbers -> runs/r33/flow_stats.json.
Usage (venv cosmos25, GPU): python r33_flow.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

R = Path("/path/to/project")
W, H = 480, 272
SW = 89


def words_pos(cx, cy):
    hx = ["left", "center-left", "center", "center-right", "right"][min(4, int(cx / W * 5))]
    vy = ["top", "upper", "middle", "lower", "bottom"][min(4, int(cy / H * 5))]
    return f"{vy} {hx}" if hx != "center" or vy != "middle" else "center"


def words_dir(dx, dy):
    a = math.degrees(math.atan2(-dy, dx)) % 360  # image y down -> screen angle, 0 = right, 90 = up
    return ["right", "up and right", "up", "up and left", "left", "down and left", "down", "down and right"][int(((a + 22.5) % 360) // 45)]


def regions(flow, secs, thr):
    mag = np.linalg.norm(flow, axis=0)
    mask = ndimage.binary_opening(mag > thr, iterations=2)
    lab, n = ndimage.label(mask)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 0.003 * W * H:
            continue
        fx, fy = flow[0, ys, xs], flow[1, ys, xs]
        cx, cy = xs.mean(), ys.mean()
        rx, ry = xs - cx, ys - cy
        r2 = rx ** 2 + ry ** 2 + 1e-6
        tang = (rx * fy - ry * fx) / np.sqrt(r2)  # > 0: clockwise on screen (y down)
        mt, mx, my = tang.mean(), fx.mean(), fy.mean()
        trans = math.hypot(mx, my)
        speed = float(mag[ys, xs].mean()) / secs  # px/s at 480 px width
        out.append({"area": int(len(xs)), "cx": float(cx), "cy": float(cy), "dx": float(mx), "dy": float(my),
                    "tang": float(mt), "speed": speed, "rot": bool(abs(mt) > 1.5 * trans and abs(mt) > thr * 0.5)})
    return sorted(out, key=lambda r: -r["area"])[:4]


def describe(rs, label):
    if not rs:
        return (f"{label}: no large region moves measurably (thin liquid streams, flames, smoke and very slow turning "
                f"may not show up here).")
    parts = []
    for r in rs:
        sp = "slowly" if r["speed"] < 15 else ("at medium speed" if r["speed"] < 60 else "fast")
        where = f"a region at the {words_pos(r['cx'], r['cy'])} (about x {100 * r['cx'] / W:.0f} %, y {100 * r['cy'] / H:.0f} % of the image)"
        if r["rot"]:
            parts.append(f"{where} is turning {'clockwise' if r['tang'] > 0 else 'counter-clockwise'} {sp}")
        else:
            parts.append(f"{where} is moving {words_dir(r['dx'], r['dy'])} {sp}")
    return f"{label}: " + "; ".join(parts) + "."


def main():
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    sys.path.insert(0, str(R / "scripts"))
    import r31_predict as P
    wts = Raft_Large_Weights.DEFAULT
    model = raft_large(weights=wts).eval().cuda()
    tf = wts.transforms()
    out_t, out_s = {}, {}

    def flow_sum(v, idx):
        tot = np.zeros((2, H, W), np.float32)
        for a, b in zip(idx[:-1], idx[1:]):
            i1 = torch.from_numpy(v[a]).permute(2, 0, 1)[None]
            i2 = torch.from_numpy(v[b]).permute(2, 0, 1)[None]
            i1, i2 = tf(i1, i2)
            with torch.no_grad():
                f = model(i1.cuda(), i2.cuda())[-1][0].cpu().numpy()
            tot += f
        return tot

    for n, fpath in P.h_items():
        v = P.read(fpath, (W, H))
        short = flow_sum(v, list(range(SW - 15, SW + 1, 3)))
        long_ = flow_sum(v, list(range(0, SW + 1, 9)) + ([SW] if SW % 9 else []))
        rs, rl = regions(short, 0.5, 2.0), regions(long_, 3.0, 3.0)
        out_s[n] = {"short": rs, "long": rl}
        out_t[n] = ("Measured motion (optical flow; the camera is fixed). " + describe(rs, "In the last 0.5 seconds") + " "
                    + describe(rl, "Over the last 3 seconds") +
                    " Use this to tell which objects are moving and how; a region can be an object, its shadow or liquid.")
        print(n, "|", out_t[n][:400], flush=True)
    (R / "runs/r33").mkdir(exist_ok=True)
    json.dump(out_t, open(R / "runs/r33/flow_text.json", "w"), indent=1)
    json.dump(out_s, open(R / "runs/r33/flow_stats.json", "w"), indent=1)
    print("flow done", len(out_t))


if __name__ == "__main__":
    main()
