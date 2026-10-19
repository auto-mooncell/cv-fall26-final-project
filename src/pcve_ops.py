"""PCVE DELETE / velocity-SET cases in the track-space interface (round 3).

Inputs as for ADD (source tracker tracks, keyed by source track name) plus the operation in inputs[INS]:
  DELETE x [AT FRAME F]          -> {"op": "delete", "target": <source track name>}
  SET x.initial_velocity TIMES k -> {"op": "force", "target": <name>, "force": (k - 1) * v_source(t_e) px/frame}
Target resolution (stand-in for the user clicking the object; uses no counterfactual trajectory): the tracker
names are generic (stone_0..), so for DELETE the target is the source object whose matched track is absent in
the edited render from t_e + 2 on; for velocity it is the object whose edited track departs first from its
source track. Group edits (SET stones...) are skipped (the model takes one target).
GT labels: tracker tracks of the edited render (as PCVE scores), keyed by source names; the deleted object has no
label after t_e.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pcve_paste as E  # noqa: E402
import oracle_sprites as O  # noqa: E402
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402


def load_op_case(e: dict, root: Path, video: bool = True):
    gt_f = next(O.CACHE.glob(f"{e['scene']}__{e['case_id']}__*.v2.npz"))
    key = gt_f.name.split("__")[-1]
    src_f = O.CACHE / f"{e['scene']}__SRC__{e['source_case_id']}__{key}"
    if not src_f.exists():  # DELETE cases are tracked with a different prompt set: use the source cache with most objects
        cands = sorted(O.CACHE.glob(f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz"),
                       key=lambda f: -len({k.split("__")[0] for k in np.load(f).files}))
        if not cands:
            return None, "no source track cache"
        src_f = cands[0]
    gt, st = TR.dedupe(O.tracks(gt_f)), TR.dedupe(O.tracks(src_f))
    t_e = int(e.get("applies_from_frame") or 0)
    dsl = e["edit_dsl"] if isinstance(e["edit_dsl"], str) else json.dumps(e["edit_dsl"])
    pair = O.match(gt, st, f=max(t_e - 1, 0))
    inv = {s: g for g, s in pair.items() if s is not None}
    inputs = {n: {"uv": TR._nan_uv(st[n]), "r": TR._radius(st[n]["area"])} for n in st if (st[n]["area"] > 0).any()}
    T = len(next(iter(st.values()))["uv"])
    labels = {s: TR._nan_uv(gt[g]) for s, g in inv.items() if s in inputs}
    case = {"e": e, "t_e": t_e, "T": T, "W": 1280, "H": 720, "src_raw": st, "pair": pair}
    if e["edit_kind"] == "DELETE":
        cand = [s for s in inputs if s not in labels or (labels[s][t_e + 2:, 0] != labels[s][t_e + 2:, 0]).all()]
        if len(cand) != 1:
            return None, f"delete target ambiguous ({cand})"
        tgt = cand[0]
        if tgt in labels:
            labels[tgt] = labels[tgt].copy()
            labels[tgt][t_e:] = np.nan
        inputs[TR.INS] = {"op": "delete", "target": tgt, "discs": []}
    else:
        m = re.search(r"SET\s+(\S+)\.initial_velocity\s+TIMES\s+([0-9.]+)", dsl)
        if not m or m.group(1) in ("stones", "balls", "mallets"):
            return None, "group or unparsed velocity edit"
        k = float(m.group(2))
        dev = {}
        for s in labels:
            d = np.linalg.norm(TR.fill(labels[s])[t_e:t_e + 12] - TR.fill(inputs[s]["uv"])[t_e:t_e + 12], axis=1)
            dev[s] = float(np.nanmean(d))
        tgt = max(dev, key=dev.get)
        v = np.gradient(P.smooth(TR.fill(inputs[tgt]["uv"])), axis=0)
        # source launch velocity: the first frames where the object moves (initial velocity edits act from t = 0)
        sp = np.linalg.norm(v, axis=1)
        t0 = int(np.argmax(sp > 0.5)) if (sp > 0.5).any() else t_e
        force = tuple(((k - 1.0) * v[max(t0, t_e)]).astype(float))
        inputs[TR.INS] = {"op": "force", "target": tgt, "force": force, "discs": [], "k": k}
        if t0 > t_e:  # the push acts when the object starts moving
            t_e = t0
            case["t_e"] = t_e
    case.update(inputs=inputs, gt=labels)
    if video:
        case["src"] = E.read(root / e["source_video"])
        case["paste"] = case["src"]
        case["H"], case["W"] = case["src"].shape[1:3]
    return case, None
