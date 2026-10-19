"""Why does the contact layer (E) hurt static kinds on TRK-Render? For static ADD cases, measure how often the
exact projected GT track itself comes within r + rd of a static intervention disc (image-plane "penetration" by
the criterion E and plausibility v2 use), how deep (min dist / (r + rd)), and how often E triggers on D4.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/path/to/project/src")
sys.path.insert(0, "/path/to/project/scripts")
import eval_trk as ET  # noqa: E402
import contact_layer as CL  # noqa: E402
import track_model as M  # noqa: E402
from tracks import INS  # noqa: E402


def overlap(uv, r, discs, t_e):
    best = np.inf
    n_in = 0
    for t in range(t_e, len(uv)):
        if np.isnan(uv[t]).any():
            continue
        q = min(np.linalg.norm(uv[t] - np.array(d[:2])) / (r + d[2]) for d in discs)
        best = min(best, q)
        n_in += q < 1
    return best, n_in


def main():
    net = M.load(Path("/path/to/project/runs/track_model/d4_static/model.pt"))
    for split in ("dev", "test"):
        rows = []
        for d in sorted((ET.ROOT / "data/trk_render" / split).glob("case_*")):
            if not (d / "target_tracks.npz").exists():
                continue
            c_trk, c_gt, meta = ET.load_case(d)
            ins = c_trk["inputs"][INS]
            if ins.get("op") or not ins.get("static") or len(c_trk["inputs"]) < 2:
                continue
            t_e, T = c_trk["t_e"], c_trk["T"]
            pred = M.predict(net, c_trk["inputs"], t_e, T, 1280, 720)
            pe = CL.apply(pred, c_trk["inputs"], t_e)
            for k, v in c_trk["inputs"].items():
                if k == INS or k not in c_gt["gt"]:
                    continue
                g_min, g_n = overlap(c_gt["gt"][k], v["r"], ins["discs"], t_e)
                p_min, p_n = overlap(pred[k], v["r"], ins["discs"], t_e)
                trig = not np.allclose(np.nan_to_num(pe[k]), np.nan_to_num(pred[k]))
                rows.append((meta["kind"], g_min, g_n, p_min, p_n, trig))
        print(f"== {split}: {len(rows)} objects in static cases")
        for kind in sorted({r[0] for r in rows}) + ["all"]:
            s = [r for r in rows if kind in ("all", r[0])]
            g = np.array([r[1] for r in s]); p = np.array([r[3] for r in s])
            print(f"{kind:7s} n={len(s):3d} GT enters r+rd: {np.mean(g < 1):.2f} (GT min ratio median {np.median(g):.2f}, "
                  f"GT frames inside mean {np.mean([r[2] for r in s]):.1f}) | D4 enters {np.mean(p < 1):.2f} | E triggers {np.mean([r[5] for r in s]):.2f}")
        s = [r for r in rows if r[5]]
        print("objects where E triggers:", len(s), " of which GT also enters r+rd:", sum(r[1] < 1 for r in s),
              " GT min ratio quartiles", np.percentile([r[1] for r in s], [25, 50, 75]).round(2) if s else "-")


if __name__ == "__main__":
    main()
