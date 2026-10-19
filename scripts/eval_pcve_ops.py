"""Round 3: track predictors on PCVE planar DELETE / velocity cases (runs/pcve_eval_root_r3): track metrics per
operation and composited renders under predictions/track_<name>/ for the official harness.
  eval_pcve_ops.py --model ops_s0=CKPT ... [--no-render]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import eval_pcve_paste as E  # noqa: E402
import pcve_ops as Q  # noqa: E402
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402

ROOT = E.ROOT / "runs/pcve_eval_root_r3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    import track_model as M
    models = {s.split("=", 1)[0]: M.load(Path(s.split("=", 1)[1])) for s in a.model}
    man = json.loads((ROOT / "benchmark_manifest.json").read_text())
    rows, skipped = [], []
    for e in man["edits"]:
        case, why = Q.load_op_case(e, ROOT, video=not a.no_render)
        if case is None:
            skipped.append((e["case_id"], why))
            continue
        T, t_e = case["T"], case["t_e"]
        noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}  # every object as filmed
        noedit[TR.INS] = np.full((T, 2), np.nan, np.float32)
        preds = {"null": TR.null_prediction(case), "noedit": noedit, "physics2d": P.predict(case["inputs"], t_e, T)}
        for name, net in models.items():
            preds[name] = M.predict(net, case["inputs"], t_e, T, 1280, 720)
        op = case["inputs"][TR.INS]["op"]
        for name, p in preds.items():
            te_ne = TR.track_error(noedit, case)
            rows.append({"scene": e["scene"], "case": e["case_id"], "op": op, "pred": name,
                         "track_pes": TR.track_pes(p, case), "err_px": TR.track_error(p, case) * 1280,
                         "pes_vs_noedit": max(-1.0, 1 - TR.track_error(p, case) / max(te_ne, 1e-9))})
            if not a.no_render:
                E.write(ROOT / "predictions" / f"track_{name}" / "videos" / e["scene"] / f"{e['case_id']}.mp4", TR.render(case, p))
        print(e["case_id"], op, case["inputs"][TR.INS]["target"], {r["pred"]: round(r["track_pes"], 2) for r in rows[-len(preds):]}, flush=True)
    import os
    out = E.ROOT / os.environ.get("PCVE_OPS_OUT", "runs/track_eval/pcve_r3_ops.json")
    out.write_text(json.dumps({"rows": rows, "skipped": skipped}, indent=1))
    print("skipped:", skipped)
    for op in ("delete", "force"):
        for name in dict.fromkeys(r["pred"] for r in rows):
            v = [r["track_pes"] for r in rows if r["op"] == op and r["pred"] == name]
            if v:
                w = [r["pes_vs_noedit"] for r in rows if r["op"] == op and r["pred"] == name]
                print(f"{op:6s} {name:10s} n={len(v)} track-PES mean {np.mean(v):+.3f} median {np.median(v):+.3f} pos {sum(x > 0 for x in v)}/{len(v)}"
                      f" | vs no-edit mean {np.mean(w):+.3f} pos {sum(x > 0 for x in w)}/{len(w)}")


if __name__ == "__main__":
    main()
