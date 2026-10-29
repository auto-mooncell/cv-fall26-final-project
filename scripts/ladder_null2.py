"""Round 22: third null arm for the context ladder (see ladder_null.py).
  vanish : after t the mover is erased (cond foreground w.r.t. the track() background replaced by that background),
           the pasted object kept -- what a full-frame regeneration that lets the ball leave the zone looks like to
           the zone-composited score.
Usage: ladder_null2.py OUT_DIR [--dir D]"""
import argparse
import json
from pathlib import Path

import numpy as np

import eval_ladder as L
from eval_heldout_pairs import foreground
from zone import zone_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--dir", type=Path, default=L.R / "data/pairs_real/test_heldout")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(a.dir.glob("pair_*.npz")):
        d = np.load(f)
        te, src, cond, tgt = int(d["t_e"]), d["source"], d["cond"], d["target"]
        z = zone_mask(src, cond, te)
        c, t = cond.astype(np.float32), tgt.astype(np.float32)
        bg = np.median(np.concatenate([c[te:], t[te:]]), axis=0)
        fg = foreground(c[te:], bg)
        g = cond.copy()
        g[te:] = np.where(fg[..., None], bg, c[te:]).round().astype(np.uint8)
        m = L.metrics(g, cond, tgt, te, z)
        m.update({"pair": f.stem, "name": "vanish", "mode": "vanish", "t_e": te})
        rows.append(m)
        print(f.stem, "vanish", "miss" if m["miss"] else f"full {m['rel_full']:+.3f} zone {m['rel_zone']:+.3f} pres {m['pres']:.1f}", flush=True)
        (a.out / "vanish.json").write_text(json.dumps(rows, indent=0))


if __name__ == "__main__":
    main()
