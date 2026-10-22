"""Round 11 B: does the preference probe predict sampled generation?

Joins per-pair probe preference (scripts/diag_e2e.py p2.json) with the per-pair generation score `rel` of
src/eval_synth_consequence.py (one sample per pair) on the same pairs. Reports Spearman(pref, rel) within each
model x data point and across points (mean pref vs mean rel). Generation scores of the same zero-shot model from
several eval files are averaged per pair.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
# (eval file, eval variant) -> (data, probe model)
GEN = [("runs/sft/v1/consequence_eval.json", "lora", "v1data", "v1_s4000"),
       ("runs/sft/v1/consequence_eval.json", "zero_shot", "v1data", "zero_shot"),
       ("runs/sft/v2/consequence_eval.json", "lora", "v1data", "v2_s4000"),
       ("runs/sft/v2/consequence_eval.json", "zero_shot", "v1data", "zero_shot_zone"),
       ("runs/sft/v4a/consequence_eval.json", "lora", "v1data", "v4a_s4000"),
       ("runs/sft/v4a/consequence_eval.json", "zero_shot", "v1data", "zero_shot_zone"),
       ("runs/sft/v4b/consequence_eval.json", "lora", "v1data", "v4b_s4000"),
       ("runs/sft/v4b/consequence_eval.json", "zero_shot", "v1data", "zero_shot_zone"),
       ("runs/sft/v3/consequence_eval_on_v1data.json", "lora", "v1data", "v3_s4000"),
       ("runs/sft/v3/consequence_eval.json", "lora", "v3data", "v3_s4000"),
       ("runs/sft/v3/consequence_eval.json", "zero_shot", "v3data", "zero_shot_zone"),
       ("runs/sft/v2/consequence_eval_on_v3data.json", "lora", "v3data", "v2_s4000"),
       ("runs/sft/v2/consequence_eval_on_v3data.json", "zero_shot", "v3data", "zero_shot_zone")]
# probe files -> data; probe set name -> eval split
PROBE = [("runs/diag_valid_zs/p2.json", "v1data", {"val": "val", "test_stroke": "test_stroke"}),
         ("runs/diag_valid/p2.json", "v1data", {"val": "val", "test_stroke": "test_stroke"}),
         ("runs/diag_e2e/p2.json", "v3data", {"v3_val": "val", "v3_stroke": "test_stroke"})]


def spearman(a, b):
    a, b = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(a, b)[0, 1])


def main():
    rel = defaultdict(list)  # (data, model, split, pair) -> generation rel samples
    for f, var, data, model in GEN:
        for x in json.loads((R / f).read_text()):
            if x["variant"] == var:
                rel[(data, model, x["split"], x["pair"])].append(x["rel"])
    pref = {}
    for f, data, smap in PROBE:
        if not (R / f).exists():
            print("missing", f)
            continue
        for x in json.loads((R / f).read_text()):
            if x["set"] in smap:
                pref[(data, x["model"], smap[x["set"]], x["pair"])] = x["pref"]
    points = defaultdict(list)
    for k, v in rel.items():
        if k in pref:
            points[k[:2]].append((pref[k], float(np.mean(v))))
    rows = []
    print(f"{'data':7s} {'model':15s}  n  mean pref  mean rel  win   rho(pref, rel)")
    for (data, model), xs in sorted(points.items()):
        p, r = np.array([a for a, _ in xs]), np.array([b for _, b in xs])
        rho = spearman(p, r) if len(xs) >= 8 else float("nan")
        rows.append({"data": data, "model": model, "n": len(xs), "pref": float(p.mean()), "rel": float(r.mean()),
                     "win": float((r > 0).mean()), "rho": rho})
        print(f"{data:7s} {model:15s} {len(xs):3d}  {p.mean():+.3f}    {r.mean():+.3f}   {(r > 0).mean():.2f}  {rho:+.2f}")
    rhos = [x["rho"] for x in rows if not np.isnan(x["rho"])]
    print(f"mean within-point Spearman {np.mean(rhos):+.2f} over {len(rhos)} points (min {min(rhos):+.2f}, max {max(rhos):+.2f})")
    if len(rows) >= 4:
        print(f"point-level Spearman (mean pref vs mean rel) {spearman([x['pref'] for x in rows], [x['rel'] for x in rows]):+.2f} "
              f"over {len(rows)} points; vs win rate {spearman([x['pref'] for x in rows], [x['win'] for x in rows]):+.2f}")
    (R / "runs/diag_valid_summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
