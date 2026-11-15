"""Round 101 (bug found auditing D95b's worst deletes, 11-15): r60.zone_of counts the DELETED object as a mover (its
predicted track is NaN after t_e while its source track is not -> deviation 1e9), so every delete's regenerated region
covers the deleted object's own source path. Inside that region H3 regenerates the object from the pinned prefix
(picnic apple_after_impact: the apple is back at frame 30 although the condition and proxy have none; toy_car after_push:
the ghost ball). Fix: the region is built from the bodies whose predicted path leaves their source path, excluding the
deleted object (no such body -> empty region: the output is the condition video). Everything else = D95b (C2b
conditions, same proxies, prompts, seeds 42 / 2 / 3).
  zones (cosmos25) -> runs/r101/zones/<id>.npz, runs/r101/zones.json"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r101"
PREDS = ("runs/r92/pred", "runs/r93v/pred", "runs/r93s/pred")


def zones():
    import r60
    import r95
    import tracks as TR
    (O / "zones").mkdir(parents=True, exist_ok=True)
    info = {}
    for d in sorted((R / "runs/r95b/inputs_D95").iterdir()):
        i = d.name
        pf = next((R / p / f"{i}.npz" for p in PREDS if (R / p / f"{i}.npz").exists()), None)
        if pf is None or not (d / "src.mp4").exists():
            continue
        case, tgt = r95.load_case(i, "DELETE")
        pz = np.load(pf)
        pred = {k: pz[k] for k in pz.files if k != tgt}
        case = dict(case)
        case["inputs"] = {k: v for k, v in case["inputs"].items() if k != tgt}
        td, box, movers = r60.zone_of(case, pred)
        z = np.zeros((96, 360, 640), bool)
        if box:
            z[:, box[1]:box[3], box[0]:box[2]] = True
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(z.reshape(-1)))
        old = np.unpackbits(np.load(R / "runs/r95/zones_D" / f"{i}.npz")["zone"])[: 96 * 360 * 640].reshape(96, 360, 640)
        info[i] = {"target": tgt, "movers": movers, "box": box, "frac_new": round(float(z[-1].mean()), 3),
                   "frac_old": round(float(old[-1].mean()), 3)}
        print(i, info[i], flush=True)
    json.dump(info, open(O / "zones.json", "w"), indent=1)


if __name__ == "__main__":
    {"zones": zones}[sys.argv[1]]()
