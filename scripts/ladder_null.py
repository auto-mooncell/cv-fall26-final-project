"""Round 22: null arms for the context ladder, scored exactly like the generated levels (eval_ladder.metrics).
  source : the pasted object erased after t and the mover continuing as in the source (what VACE continuation did
           in the strips) -> measures how much rel_zone an erasure alone earns.
  freeze : frame t repeated after t (mover stuck at the insertion frame, object present).
  stop   : source before t; after t the mover frozen at frame t's position and the object erased.
No GPU, no model. Usage: ladder_null.py OUT_DIR [--dir D]"""
import argparse
import json
from pathlib import Path

import numpy as np

import eval_ladder as L
from zone import zone_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--dir", type=Path, default=L.R / "data/pairs_real/test_heldout")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = {"source": [], "freeze": []}
    for f in sorted(a.dir.glob("pair_*.npz")):
        d = np.load(f)
        te, src, cond, tgt = int(d["t_e"]), d["source"], d["cond"], d["target"]
        z = zone_mask(src, cond, te)
        gens = {"source": src, "freeze": np.concatenate([cond[:te], np.repeat(cond[te:te + 1], L.E.T - te, 0)])}
        for k, g in gens.items():
            m = L.metrics(g, cond, tgt, te, z)
            m.update({"pair": f.stem, "name": k, "mode": k, "t_e": te})
            rows[k].append(m)
            print(f.stem, k, "miss" if m["miss"] else f"full {m['rel_full']:+.3f} zone {m['rel_zone']:+.3f} pres {m['pres']:.1f}", flush=True)
    for k, r in rows.items():
        (a.out / f"{k}.json").write_text(json.dumps(r, indent=0))


if __name__ == "__main__":
    main()
