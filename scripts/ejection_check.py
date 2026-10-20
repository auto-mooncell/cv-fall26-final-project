"""How often does the inserted intervention overlap a scene object at t_e (the simulator then ejects it)?
Proxy: an object whose target track departs from its source track by > 0.5 r within 2 frames of t_e (a genuine
collision needs the mover to travel to the obstacle first; insertions are placed on a future path, t_c >= t_e + 6)."""
import glob, json
import numpy as np
R = "/path/to/project"


def eject(src, tgt, r, t_e, valid):
    t = min(t_e + 2, src.shape[-2] - 1)
    d = np.linalg.norm(tgt[..., t, :] - src[..., t, :], axis=-1)
    return (d > 0.5 * np.maximum(r, 2)) & valid


for name in ("train/shard_000", "val_static/shard_000", "test_stroke/shard_000"):
    z = np.load(f"{R}/data/tracks_v2/{name}.npz")
    S = len(z["t_e"])
    te = np.minimum(z["t_e"] + 2, z["src_uv"].shape[2] - 1)
    ar = np.arange(S)
    d = np.linalg.norm(z["tgt_uv"][ar, :, te] - z["src_uv"][ar, :, te], axis=-1)
    e = ((d > 0.5 * np.maximum(z["r_px"], 2)) & z["obj_mask"]).any(1)
    st = z["static"]
    print(f"{name:22s} samples {S}: any object ejected at insertion {e.mean():.3f} (static {e[st].mean():.3f}, dynamic {e[~st].mean():.3f})")
for split in ("dev", "test"):
    rows = []
    for d in sorted(glob.glob(f"{R}/data/trk_render/{split}/case_*")):
        g = np.load(d + "/gt.npz"); m = json.load(open(d + "/meta.json"))
        if "op" in g.files and int(g["op"]):
            continue
        ej = eject(g["src_uv"], g["tgt_uv"], g["r_px"], int(g["t_e"]), np.ones(len(g["r_px"]), bool))
        rows.append((m["kind"], ej.any(), d.split("/")[-1]))
    for k in sorted({r[0] for r in rows}):
        s = [r for r in rows if r[0] == k]
        print(f"TRK {split} {k:7s} n={len(s):3d} ejected {np.mean([r[1] for r in s]):.2f}")
    print("TRK", split, "all", round(np.mean([r[1] for r in rows]), 3))
    if split == "dev" or split == "test":
        print("  ejected review cases:", [f"{split}_{r[2]}" for r in rows if r[1] and f"{split}_{r[2]}" in json.load(open(f"{R}/runs/review_r4gt/key.json"))])
