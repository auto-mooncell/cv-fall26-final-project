"""Round 36 M6 traces = round-34 v2 traces + a texture test (local Sobel magnitude, 9x9 mean, on the switch frame
>= GT / 255; plain walls fail it). Raw tracks saved to runs/r36/tracks/<item>.npz. Out runs/r36/trace/.
Round 34 M3, step 1: motion-trace images for set H (venv cosmos25 + AniControl's co-tracker code, CoTracker3 offline,
cc-by-nc-4.0, research use).
30 frames over the 3 s prefix (source frames 0..87 every 3, plus 89 = switch) at 640x360. A grid (grid_size 40) is queried
at the switch frame and tracked backward. Points whose largest distance from their switch-frame position exceeds 5 px
(while visible) are drawn on the switch frame as polylines coloured by time (blue = 3 s ago -> red = now), with a dot at the
current position. -> runs/r34/trace/<item>.png and runs/r34/trace_stats.json (moving point count per item).
Usage: python r34_trace.py"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

GT = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0

R = Path("/path/to/project")
CT = Path("/path/to/AniControl/external/co-tracker")
CK = Path("/path/to/AniControl/artifacts/research/models/cotracker3/checkpoint/scaled_offline.pth")
W, H = 640, 360
SW = 89


def colour(a):  # a in [0, 1]: 0 = old (blue), 1 = now (red)
    return (int(255 * a), int(80 * (1 - abs(2 * a - 1))), int(255 * (1 - a)))


def main():
    sys.path.insert(0, str(CT))
    sys.path.insert(0, str(R / "scripts"))
    from cotracker.predictor import CoTrackerPredictor
    import r31_predict as P
    model = CoTrackerPredictor(checkpoint=str(CK), offline=True, v2=False, window_len=60).cuda().eval()
    out = R / "runs/r36/trace"
    (R / "runs/r36/tracks").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    idx = list(range(0, SW, 3)) + [SW]
    for n, f in P.h_items():
        v = P.read(f, (W, H))
        fr = np.stack([v[i] for i in idx])  # T,H,W,3
        vid = torch.from_numpy(fr).permute(0, 3, 1, 2)[None].float().cuda()
        with torch.no_grad():
            tr, vis = model(vid, grid_size=40, grid_query_frame=len(idx) - 1, backward_tracking=True)
        tr, vis = tr[0].cpu().numpy(), vis[0].cpu().numpy()  # T,N,2 ; T,N
        last = tr[-1]
        d = np.linalg.norm(tr - last[None], axis=-1) * vis
        # v2 filter (after looking at the v1 sheet, before any prediction): drift on flat walls jitters back and forth,
        # so a moving point also needs a consistent direction (net / path > 0.4) and >= 2 moving grid neighbours.
        step = np.linalg.norm(np.diff(tr, axis=0), axis=-1) * (vis[1:] * vis[:-1])
        path = step.sum(0) + 1e-6
        cand = (d.max(0) > 6.0) & (d.max(0) / path > 0.4)
        g = int(round(np.sqrt(tr.shape[1])))
        moving = []
        if g * g == tr.shape[1]:
            cg = cand.reshape(g, g)
            pad = np.pad(cg, 1)
            nb = sum(np.roll(np.roll(pad, a, 0), b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0))[1:-1, 1:-1]
            moving = np.nonzero((cg & (nb >= 2)).reshape(-1))[0]
        else:
            moving = np.nonzero(cand)[0]
        gray = v[SW].astype(np.float32).mean(-1)
        gm = ndimage.uniform_filter(np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1)) / 8.0, 9)
        xy = np.clip(np.round(last).astype(int), 0, [W - 1, H - 1])
        tex = gm[xy[:, 1], xy[:, 0]]
        moving = np.array([j for j in moving if tex[j] >= GT], dtype=int)
        np.savez_compressed(R / "runs/r36/tracks" / f"{n}.npz", tracks=tr, vis=vis, tex=tex)
        im = Image.fromarray(v[SW]).convert("RGB")
        dr = ImageDraw.Draw(im)
        T = len(idx)
        for j in moving:
            for t in range(T - 1):
                if vis[t, j] and vis[t + 1, j]:
                    dr.line([tuple(tr[t, j]), tuple(tr[t + 1, j])], fill=colour((t + 1) / (T - 1)), width=2)
            x, y = last[j]
            dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 0, 0))
        im.save(out / f"{n}.png")
        stats[n] = {"moving": int(len(moving)), "points": int(tr.shape[1])}
        print(n, stats[n], flush=True)
    json.dump(stats, open(R / "runs/r36/trace_stats.json", "w"), indent=1)
    print("trace done", len(stats))


if __name__ == "__main__":
    main()
