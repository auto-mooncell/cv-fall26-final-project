"""Evaluate counterfactual track predictors on PCVE ADD: track error, track-PES, and composited renders.

Predictors: null (paste_only in track space), physics2d (src/track_physics2d.py), learned (--learned CKPT,
src/track_model.py), gt (oracle, sanity check). Renders go to predictions/track_<name>/videos/... so the
official harness can score them (scripts/slurm/gate0_pcve_eval.sbatch with BASELINES=track_<name>).
Writes runs/track_eval/<tag>.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import eval_pcve_paste as E  # noqa: E402
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="physics2d")
    ap.add_argument("--learned", type=Path, default=None)
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    learned = None
    if a.learned:
        import track_model as M
        learned = M.load(a.learned)
    rows = []
    for e in TR.add_cases():
        case = TR.load_case(e)
        T, t_e = case["T"], case["t_e"]
        preds = {"null": TR.null_prediction(case),
                 "physics2d": P.predict(case["inputs"], t_e, T),
                 "gt": {k: v for k, v in case["gt"].items()}}
        if learned is not None:
            preds["learned"] = M.predict(learned, case["inputs"], t_e, T, case["W"], case["H"])
        row = {"case": e["case_id"], "scene": e["scene"]}
        for name, p in preds.items():
            row[f"{name}_te_px"] = round(TR.track_error(p, case) * case["W"], 2)
            row[f"{name}_track_pes"] = round(TR.track_pes(p, case), 3)
        rows.append(row)
        print(row, flush=True)
        if not a.no_render:
            for name in [n for n in preds if n not in ("null",)]:
                tag = "track_gt" if name == "gt" else f"track_{a.tag if name != 'physics2d' else 'physics2d'}"
                if name == "learned":
                    tag = f"track_{a.tag}"
                E.write(E.EVAL / "predictions" / tag / "videos" / e["scene"] / f"{e['case_id']}.mp4", TR.render(case, preds[name]))
    out = E.ROOT / "runs/track_eval" / f"{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    for name in [k[:-10] for k in rows[0] if k.endswith("_track_pes")]:
        v = [r[f"{name}_track_pes"] for r in rows]
        print(f"{name:10s} track-PES mean {np.mean(v):+.3f} median {np.median(v):+.3f} pos {sum(x > 0 for x in v)}/{len(v)}"
              f"  TE {np.mean([r[f'{name}_te_px'] for r in rows]):.1f}px")


if __name__ == "__main__":
    main()
