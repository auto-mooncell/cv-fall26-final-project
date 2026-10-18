"""Precompute the explicit image-plane physics prediction (src/track_physics2d.py) for every sample of a track
dataset split, as an input channel for the hybrid model (round 2, option D).

Reads DATA/<split>/shard_XXX.npz, writes DATA/<split>_phys/shard_XXX.npz with phys_uv (S, NMAX, T, 2) and
phys_ins (S, T, 2) in pixels. Inputs are the clean simulated source tracks (training-time noise augmentation is
not propagated to this channel; at test time the channel is computed from tracker tracks).
  precompute_physics2d.py DATA SPLIT [SPLIT ...] --workers 32
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import track_physics2d as P  # noqa: E402
from tracks import INS  # noqa: E402

T = 96


def one(args):
    src_uv, r_px, om, discs, dm, static, t_e = args
    inputs = {}
    names = []
    for i in range(len(om)):
        if om[i]:
            inputs[f"o{i}"] = {"uv": src_uv[i], "r": float(r_px[i])}
            names.append(i)
    dl = [tuple(map(float, d)) for d, m in zip(discs, dm) if m]
    c = np.mean(np.array(dl)[:, :2], 0) if static and len(dl) > 1 else np.array(dl[0][:2])
    inputs[INS] = {"uv": np.full((T, 2), np.nan, np.float32), "c": c.astype(np.float32), "r": max(d[2] for d in dl),
                   "static": bool(static), "discs": dl}
    try:
        out = P.predict(inputs, int(t_e), T)
    except Exception:  # noqa: BLE001  degenerate sample: fall back to the source (null)
        out = {f"o{i}": src_uv[i] for i in names}
        out[INS] = np.repeat(c[None], T, 0)
    phys = np.full((len(om), T, 2), np.nan, np.float32)
    for i in names:
        phys[i] = out[f"o{i}"]
    return phys, out[INS].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    with mp.Pool(a.workers) as pool:
        for split in a.splits:
            out_dir = a.data / f"{split}_phys"
            out_dir.mkdir(exist_ok=True)
            for f in sorted((a.data / split).glob("shard_*.npz")):
                if (out_dir / f.name).exists():
                    continue
                z = np.load(f)
                jobs = list(zip(z["src_uv"], z["r_px"], z["obj_mask"], z["discs"], z["disc_mask"], z["static"], z["t_e"]))
                res = pool.map(one, jobs, chunksize=32)
                np.savez_compressed(out_dir / f.name, phys_uv=np.stack([r[0] for r in res]), phys_ins=np.stack([r[1] for r in res]))
                print(split, f.name, len(res), flush=True)


if __name__ == "__main__":
    main()
