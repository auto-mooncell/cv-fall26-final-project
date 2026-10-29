"""Round 22: validate track v2 on the saved ladder videos (12 duck pairs x cont / edit / i2v), the r20 E5 / E0 videos
and the three null arms rebuilt on the fly. Prints v1 (rel_zone as stored) next to v2. Usage: track_v2_check.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["/path/to/project/src", "/path/to/project/scripts"]
from eval_heldout_pairs import foreground, track  # noqa: E402
from track_v2 import track2  # noqa: E402
from zone import zone_mask  # noqa: E402

R = Path("/path/to/project")
PD = R / "data/pairs_real/test_heldout"
arms = {"cont": R / "runs/ladder/heldout/videos/cont_scene", "edit": R / "runs/ladder/heldout/videos/edit_scene",
        "i2v": R / "runs/ladder/heldout/videos/i2v_scene", "e5": R / "runs/r20_heldout/videos/r20_e5", "e0": R / "runs/r20_heldout/videos/r20_e0"}
pairs = [f"pair_piq_ball_hits_duck_center_{i:04d}" for i in range(12)]
out = {}
for p in pairs:
    d = np.load(PD / f"{p}.npz")
    te, src, cond, tgt, im = int(d["t_e"]), d["source"], d["cond"], d["target"], d["insert_mask"]
    z = zone_mask(src, cond, te)
    c, t = cond.astype(np.float32), tgt.astype(np.float32)
    bg = np.median(np.concatenate([c[te:], t[te:]]), axis=0)
    fg = foreground(c[te:], bg)
    van = cond.copy(); van[te:] = np.where(fg[..., None], bg, c[te:]).round().astype(np.uint8)
    gens = {"source": src, "freeze": np.concatenate([cond[:te], np.repeat(cond[te:te + 1], 49 - te, 0)]), "vanish": van, "physics": tgt}
    for a, dd in arms.items():
        f = dd / f"{p}_s42.npz"
        if f.exists():
            gens[a] = np.load(f)["gen"]
    line = p[-4:]
    for a, g in gens.items():
        gz = np.where(z[..., None], g, cond)  # zone composite, as rel_zone
        v1 = track(gz, cond, tgt, te); v2 = track2(gz, cond, tgt, te, im)
        if v1 is None or v2 is None:
            line += f" | {a} miss"; continue
        out.setdefault(a, []).append((v1[0], v2["rel_mover"], v2["obj_change"]))
        line += f" | {a} v1 {v1[0]:+.2f} v2 {v2['rel_mover']:+.2f} oc {v2['obj_change']:.2f}"
    print(line, flush=True)
print("\nmeans over the 12 pairs: v1 / v2 / obj_change")
for a, rs in out.items():
    r = np.array(rs)
    print(f"{a:8s} n={len(r)} v1 {r[:, 0].mean():+.3f}  v2 {r[:, 1].mean():+.3f}  obj_change {r[:, 2].mean():.2f}")
json.dump({a: rs for a, rs in out.items()}, open(R / "runs/ladder/heldout/track_v2_check.json", "w"))
