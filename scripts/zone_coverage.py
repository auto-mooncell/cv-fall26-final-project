"""Coverage of true consequences by the dynamic-zone mask, for several dilation sizes (CPU)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/path/to/project/src")
import zone  # noqa: E402

R = Path("/path/to/project")
fracs = (0.04, 0.06, 0.09)
out = {}
for split in ("val", "test_stroke"):
    rows = {f: [] for f in fracs}
    for p in sorted((R / "data/pairs_v1" / split).glob("pair_*.npz"))[:60]:
        d = np.load(p)
        src, cond, tgt, t_e = d["source"], d["cond"], d["target"], int(d["t_e"])
        for f in fracs:
            m = zone.zone_mask(src, cond, t_e, dilate_frac=f)
            rows[f].append(zone.coverage(m, cond, tgt, t_e))
    out[split] = rows
    for f in fracs:
        c = [r["coverage"] for r in rows[f]]
        print(f"{split:12s} dilate {f:.2f}: coverage mean {np.mean(c):.3f} median {np.median(c):.3f} "
              f"p10 {np.percentile(c, 10):.3f} area {np.mean([r['zone_area_frac'] for r in rows[f]]):.3f}")

# PCVE ADD cases at the working resolution
import eval_pcve_paste as E  # noqa: E402
m = json.loads((E.EVAL / "benchmark_manifest.json").read_text())
for e in [x for x in m["edits"] if x["edit_kind"] == "ADD"]:
    src, tgt = E.read(E.EVAL / e["source_video"]), E.read(E.EVAL / e["edited_video"])
    t_e = int(e.get("applies_from_frame") or 0)
    paste, _ = E.build_paste(src, tgt, t_e)
    s_small, ts = E.down(src, t_e); p_small, _ = E.down(paste, t_e); t_small, _ = E.down(tgt, t_e)
    res = []
    for f in fracs:
        mk = zone.zone_mask(s_small, p_small, ts, dilate_frac=f)
        c = zone.coverage(mk, p_small, t_small, ts)
        res.append(f"{f:.2f}: cov {c['coverage']:.2f} area {c['zone_area_frac']:.2f}")
    print(f"PCVE {e['case_id']:28s} " + " | ".join(res))
