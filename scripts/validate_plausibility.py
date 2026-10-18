"""Validate the GT-free plausibility metric on PCVE ADD, where GT tracks exist (pre-registered 2026-10-18).

For null / physics2d / learned / gt predictions on each case: track-PES (needs GT) and plausibility (does not).
Reports per-predictor means and the Spearman correlation between the two over all (predictor, case) pairs.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import plausibility as PL  # noqa: E402
import track_model as M  # noqa: E402
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else TR.E.ROOT / "runs/track_model/v1/model.pt"
    net = M.load(ckpt)
    rows = []
    for e in TR.add_cases():
        case = TR.load_case(e)
        T, t_e = case["T"], case["t_e"]
        preds = {"null": TR.null_prediction(case), "physics2d": P.predict(case["inputs"], t_e, T),
                 "learned": M.predict(net, case["inputs"], t_e, T, case["W"], case["H"]), "gt": dict(case["gt"])}
        for name, p in preds.items():
            s = PL.score(p, case["inputs"], t_e)
            rows.append({"case": e["case_id"], "pred": name, "track_pes": round(TR.track_pes(p, case), 3),
                         **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}})
            print(rows[-1], flush=True)
    out = TR.E.ROOT / "runs/track_eval/plausibility_validation_pcve.json"
    out.write_text(json.dumps(rows, indent=1))
    for name in ("null", "physics2d", "learned", "gt"):
        sel = [r for r in rows if r["pred"] == name]
        print(f"{name:10s} track-PES {np.mean([r['track_pes'] for r in sel]):+.3f}  plausibility "
              f"{np.nanmean([r['plausibility'] for r in sel]):.3f}  pen {np.nanmean([r['penetration'] for r in sel]):.2f}  "
              f"resp {np.nanmean([r['response'] for r in sel]):.2f}  energy {np.nanmean([r['energy'] for r in sel]):.2f}  pres {np.nanmean([r['preservation'] for r in sel]):.2f}")
    ok = [r for r in rows if not np.isnan(r["plausibility"])]
    print("Spearman(plausibility, track-PES) over", len(ok), "pairs:",
          round(spearman([r["plausibility"] for r in ok], [r["track_pes"] for r in ok]), 3))


if __name__ == "__main__":
    main()
