"""Round 81: the path predictor deleted the wrong body in every domino delete. r60.resolve matched the benchmark name
"domino_1" (1-based: the first domino) as a substring of the tracker id "domino_001" (0-based: the second domino); the
condition video (round 77) removes the right one (domino_000), so the prediction, the region and the proxy described a
different edit from the condition. Here the four domino deletes are re-predicted with the deleted body = the round-77
target (runs/r77/oracle.json, the same identity the condition already uses), same physics (track_physics2d), and their
regions recomputed (r60.zone_of). Every other case keeps its round-60 prediction and region (symlinked).
  predict (CPU) -> runs/r81/pred/<id>.npz, runs/r81/zones/<id>.npz (+ links for the rest)
Then r80.build with R80_PRED=runs/r81/pred R80_QZDIR=inputs_QZx R80_ONLY=<the four> rebuilds their ROSE proxies."""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r81"
IDS = ["domino_chain__edit_remove_domino_1", "domino_chain__edit_remove_domino_1_mid_fall",
       "domino_chain__edit_remove_domino_2", "domino_chain__edit_remove_domino_3"]


def predict():
    import r60
    import track_physics2d as PH
    import tracks as TR
    orc = json.load(open(os.environ.get("R77_ORACLE", str(R / "runs/r77/oracle.json"))))
    (O / "pred").mkdir(parents=True, exist_ok=True)
    (O / "zones").mkdir(parents=True, exist_ok=True)
    man = r60.manifest()
    rep = {}
    for i in IDS:
        e = dict(man[i])
        old = e.get("object_id")
        e["object_id"] = orc[i]["oracle"]
        case, why = r60.load(e)
        assert case is not None, (i, why)
        assert case["inputs"][TR.INS]["target"] == orc[i]["oracle"], case["inputs"][TR.INS]
        pred = PH.predict(case["inputs"], case["t_e"], case["T"])
        np.savez_compressed(O / "pred" / f"{i}.npz", **{k: v for k, v in pred.items()})
        r = {"benchmark_name": old, "target": orc[i]["oracle"], "t_e": case["t_e"]}
        if case.get("gt"):
            noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
            te_p, te_0 = TR.track_error(pred, case), TR.track_error(noedit, case)
            r["track_pes"] = round(max(-1.0, 1 - te_p / max(te_0, 1e-9)), 3)
        td, box, movers = r60.zone_of(case, pred)
        z = np.zeros((96, 360, 640), bool)
        if box:
            z[:, box[1]:box[3], box[0]:box[2]] = True
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(z.reshape(-1)))
        r.update(box=box, movers=movers)
        rep[i] = r
        print(i, r, flush=True)
    for f in (R / "runs/r60/zones").glob("*.npz"):
        d = O / "zones" / f.name
        if not d.exists():
            os.symlink(os.path.realpath(f), d)
    json.dump(rep, open(O / "predict.json", "w"), indent=1)


if __name__ == "__main__":
    {"predict": predict}[sys.argv[1]]()
