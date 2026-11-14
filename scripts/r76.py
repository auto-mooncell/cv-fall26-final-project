"""Round 76: a causal-chain counterfactual for DELETE (no reconstruction, no GT).
Source tracks (round-60 inputs) + the target resolved from the instruction (round-75 pick + SAM2 mask -> nearest track at
the edit frame, or a new track from the mask). Contacts in the source after the edit frame: two bodies whose centres come
within 1.2 (r_a + r_b) + 4 px (1280 px) and that were not already that close at the edit frame. Starting from the removed
target, every body that touches the affected set (in time order) joins it; from its first such contact it continues its
pre-contact motion (velocity over the 3 frames before contact, speed decaying with the pre-contact deceleration, at rest
stays at rest). The target is removed from the edit frame; every other body is copied from the source.
  track  -> runs/r76/track.json (track-PES per delete, CH rule and the round-60 predictor), runs/r76/pred/<id>.npz"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r76"


def r75_target(i, case):
    """name of the source track that the round-75 resolver picked, or a new track built from its SAM2 mask"""
    import tracks as TR
    f = R / "runs/r75/masks" / f"{i}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    m = np.unpackbits(z["m"])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)
    t_e, T = case["t_e"], case["T"]
    T = min(T, len(m))
    cen = np.full((case["T"], 2), np.nan, np.float32)
    area = np.zeros(case["T"])
    for t in range(t_e, T):
        ys, xs = np.nonzero(m[t])
        if len(xs):
            cen[t] = (xs.mean(), ys.mean())
            area[t] = len(xs)
    if np.isnan(cen[t_e, 0]):
        return None
    best, bd = None, 1e9
    for n, v in case["inputs"].items():
        if n == TR.INS:
            continue
        uv = TR.fill(v["uv"])
        if t_e < len(uv) and not np.isnan(uv[t_e, 0]):
            d = float(np.linalg.norm(uv[t_e] - cen[t_e]))
            if d < bd:
                best, bd = n, d
    r = float(np.sqrt(np.median(area[area > 0]) / np.pi))
    if best is not None and bd < max(25.0, 0.8 * r):
        return best
    uv = cen.copy()
    uv[:t_e] = cen[t_e]
    case["inputs"]["__r75_target"] = {"uv": uv, "r": r}
    return "__r75_target"


def chain(case, tgt):
    import tracks as TR
    T, t_e = case["T"], case["t_e"]
    U = {n: TR.fill(v["uv"])[:T].astype(np.float64) for n, v in case["inputs"].items() if n != TR.INS}
    rad = {n: float(case["inputs"][n]["r"]) for n in U}
    names = sorted(U)
    ev = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            na, nb = names[a], names[b]
            d = np.linalg.norm(U[na] - U[nb], axis=1)
            thr = 1.2 * (rad[na] + rad[nb]) + 4
            if t_e < T and d[t_e] <= thr:  # already in contact at the edit frame (resting contact): not an event
                continue
            hit = np.nonzero((d <= thr) & (np.arange(T) >= t_e))[0]
            if len(hit):
                ev.append((int(hit[0]), na, nb))
    ev.sort()
    affected, changed = {tgt}, {}
    for t, a, b in ev:
        for x, y in ((a, b), (b, a)):
            if x in affected and y not in affected:
                affected.add(y)
                changed[y] = t
    pred = {n: U[n].copy() for n in U}
    pred[tgt][t_e:] = np.nan
    for n, tc in changed.items():
        p = U[n]
        a0 = max(t_e, tc - 3)
        if tc - a0 < 1:
            v = np.zeros(2)
        else:
            v = (p[tc] - p[a0]) / (tc - a0)
        s0 = float(np.linalg.norm(v))
        w0 = max(t_e, tc - 8)
        sp = np.linalg.norm(np.diff(p[w0:tc + 1], axis=0), axis=1) if tc - w0 >= 2 else np.array([s0])
        dec = max(0.0, -float(np.polyfit(np.arange(len(sp)), sp, 1)[0])) if len(sp) >= 3 else 0.0
        dirv = v / s0 if s0 > 1e-6 else np.zeros(2)
        q = p[tc].copy()
        s = s0
        for t in range(tc + 1, T):
            s = max(0.0, s - dec)
            q = q + dirv * s
            pred[n][t] = q
    return pred, sorted(changed), ev


def chain2(case, tgt):
    """Amendment (CH2): events from motion, not proximity. An event (t, cause a, body b) is a motion onset of b (smoothed
    speed < 0.5 px/frame before, > 2 after) or a deflection of b (|v_after - v_before| > max(2, 0.3 |v_before|), 3-frame
    windows), at t >= t_e, with the nearest other body a within 1.6 (r_a + r_b) + 10 px at t. Chain from the target as
    CH. Extrapolation is clamped to the frame (a body that leaves it stays at the border)."""
    import tracks as TR
    T, t_e = case["T"], case["t_e"]
    U = {n: TR.fill(v["uv"])[:T].astype(np.float64) for n, v in case["inputs"].items() if n != TR.INS}
    rad = {n: float(case["inputs"][n]["r"]) for n in U}
    names = sorted(U)
    ev = []
    for b in names:
        p = U[b]
        v = np.vstack([np.zeros((1, 2)), np.diff(p, axis=0)])
        for t in range(max(t_e, 3), T - 3):
            vb, va = v[t - 3:t].mean(0), v[t + 1:t + 4].mean(0)
            sb, sa = np.linalg.norm(vb), np.linalg.norm(va)
            onset = sb < 0.5 and sa > 2.0
            defl = np.linalg.norm(va - vb) > max(2.0, 0.3 * sb) and sb >= 0.5
            if not (onset or defl):
                continue
            best, bd = None, 1e9
            for a in names:
                if a == b:
                    continue
                d = float(np.linalg.norm(U[a][t] - p[t]))
                if d < bd:
                    best, bd = a, d
            if best is not None and bd <= 1.6 * (rad[best] + rad[b]) + 10:
                ev.append((t, best, b))
    ev.sort()
    affected, changed = {tgt}, {}
    for t, a, b in ev:
        if a in affected and b not in affected:
            affected.add(b)
            changed[b] = t
    pred = {n: U[n].copy() for n in U}
    pred[tgt][t_e:] = np.nan
    for n, tc in changed.items():
        p = U[n]
        a0 = max(t_e, tc - 3)
        v = (p[tc] - p[a0]) / (tc - a0) if tc - a0 >= 1 else np.zeros(2)
        s0 = float(np.linalg.norm(v))
        w0 = max(t_e, tc - 8)
        sp = np.linalg.norm(np.diff(p[w0:tc + 1], axis=0), axis=1) if tc - w0 >= 2 else np.array([s0])
        dec = max(0.0, -float(np.polyfit(np.arange(len(sp)), sp, 1)[0])) if len(sp) >= 3 else 0.0
        dirv = v / s0 if s0 > 1e-6 else np.zeros(2)
        q, s = p[tc].copy(), s0
        for t in range(tc + 1, T):
            s = max(0.0, s - dec)
            q = np.clip(q + dirv * s, [0, 0], [1279, 719])
            pred[n][t] = q
    return pred, sorted(changed), ev


def track2():
    """CH2 with the benchmark's target name (round 60's resolver, labels only) to test the path rule alone, and CH2 with
    the round-75 instruction-resolved target (end to end)."""
    import r60
    import tracks as TR
    O.mkdir(parents=True, exist_ok=True)
    (O / "pred2").mkdir(exist_ok=True)
    tr60 = json.load(open(R / "runs/r60/track.json"))
    rows = {}
    for i, e in r60.manifest().items():
        if e["edit_kind"] != "DELETE":
            continue
        _orig = r60.resolve
        r60.resolve = lambda tgt, inputs, st, ee: (_orig(tgt, inputs, st, ee) or "__none__")
        case, why = r60.load(e)
        r60.resolve = _orig
        if case is None or not case.get("gt"):
            rows[i] = {"skip": why}
            continue
        name_tgt = case["inputs"].get(TR.INS, {}).get("target")
        case["inputs"].pop(TR.INS, None)
        gt_all = dict(case["gt"])
        r = {"t_e": case["t_e"], "P60": tr60.get(i, {}).get("track_pes")}
        noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items()}
        for lab, tgt in (("oracle_name", name_tgt if name_tgt in case["inputs"] else None), ("r75", r75_target(i, case))):
            if tgt is None:
                r[lab] = None
                continue
            case["gt"] = {k: v for k, v in gt_all.items() if k != tgt and k != name_tgt}
            pred, ch, ev = chain2(case, tgt)
            ne = {k: v for k, v in noedit.items()}
            te_p, te_0 = TR.track_error(pred, case), TR.track_error(ne, case)
            r[lab] = round(max(-1.0, 1 - te_p / max(te_0, 1e-9)), 3) if te_0 == te_0 and te_p == te_p and te_0 > 1e-6 else None
            r[lab + "_tgt"], r[lab + "_changed"] = tgt, ch
            if lab == "oracle_name":
                np.savez_compressed(O / "pred2" / f"{i}.npz", **pred)
        rows[i] = r
        print(i, r, flush=True)
    json.dump(rows, open(O / "track2.json", "w"), indent=1)
    for lab in ("oracle_name", "r75"):
        ok = [r for r in rows.values() if r.get(lab) is not None]
        both = [r for r in ok if r.get("P60") is not None]
        print(lab, "n", len(ok), "CH2", round(float(np.mean([r[lab] for r in ok])), 3) if ok else None,
              "| with P60 n", len(both), "CH2", round(float(np.mean([r[lab] for r in both])), 3) if both else None,
              "P60", round(float(np.mean([r["P60"] for r in both])), 3) if both else None, flush=True)


def track():
    import r60
    import tracks as TR
    O.mkdir(parents=True, exist_ok=True)
    (O / "pred").mkdir(exist_ok=True)
    tr60 = json.load(open(R / "runs/r60/track.json"))
    rows = {}
    for i, e in r60.manifest().items():
        if e["edit_kind"] != "DELETE":
            continue
        # round-60 loader for tracks and GT labels; its name-based resolver is only used for the GT labels (scoring),
        # never for the target: an unresolved name becomes a dummy so the case still loads
        _orig_resolve = r60.resolve
        r60.resolve = lambda tgt, inputs, st, ee: (_orig_resolve(tgt, inputs, st, ee) or "__none__")
        case, why = r60.load(e)
        r60.resolve = _orig_resolve
        if case is None or not case.get("gt"):
            rows[i] = {"skip": why}
            print(i, "SKIP", why, flush=True)
            continue
        tgt = r75_target(i, case)
        if tgt is None:
            rows[i] = {"skip": "no r75 target"}
            print(i, "SKIP no r75 target", flush=True)
            continue
        case["inputs"].pop(TR.INS, None)
        # labels: the deleted target is not scored (as round 60)
        case["gt"] = {k: v for k, v in case["gt"].items() if k != tgt}
        pred, ch, ev = chain(case, tgt)
        noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items()}
        te_p, te_0 = TR.track_error(pred, case), TR.track_error(noedit, case)
        tp = round(max(-1.0, 1 - te_p / max(te_0, 1e-9)), 3) if te_0 == te_0 and te_p == te_p else None
        rows[i] = {"t_e": case["t_e"], "target": tgt, "changed": ch, "n_events": len(ev), "CH": tp,
                   "err_px": round(te_p * 1280, 1) if te_p == te_p else None, "noedit_px": round(te_0 * 1280, 1) if te_0 == te_0 else None,
                   "P60": tr60.get(i, {}).get("track_pes")}
        np.savez_compressed(O / "pred" / f"{i}.npz", **{k: v for k, v in pred.items()})
        print(i, rows[i], flush=True)
    json.dump(rows, open(O / "track.json", "w"), indent=1)
    ok = [r for r in rows.values() if r.get("CH") is not None]
    both = [r for r in ok if r.get("P60") is not None]
    print("n", len(ok), "CH", round(float(np.mean([r["CH"] for r in ok])), 3),
          "| on the", len(both), "with P60: CH", round(float(np.mean([r["CH"] for r in both])), 3),
          "P60", round(float(np.mean([r["P60"] for r in both])), 3), flush=True)


if __name__ == "__main__":
    {"track": track, "track2": track2}[sys.argv[1]]()
