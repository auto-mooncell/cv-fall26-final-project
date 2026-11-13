"""Round 71A' (amendment): pick the structure hypothesis by forecasting the source, not by replaying it.
Each candidate (no structure, VLM reading seed 0/1/2) is fitted on the first half of the source motion window
[t_e, t_m) and simulated forward; its error on the unseen second half [t_m, T) is the gate score. Structured fits are
warm-started from the no-structure fit so both candidates start from the same per-body parameters.
The edit prediction of the picked candidate is the full-source fit already scored in rounds 62 / 63 (E3d / EH3d per seed).
  run [ids] -> runs/r71/holdout_rows.json, runs/r71/s71a2.json"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r71"


def windowed(sc, t_m):
    """Restrict the fitting loss of a Scene to [t_e, t_m)."""
    def loss(x):
        o = sc.sim(sc.params(x))
        err = [np.nanmean(np.linalg.norm(o[b][sc.t_e:t_m] - sc.xy[b][sc.t_e:t_m], axis=1)) for b in sc.b]
        err = [v for v in err if v == v]
        return float(np.mean(err)) if err else 0.0
    sc.loss = loss
    return sc


def item(args):
    i, e = args
    import r61
    import r62_engine as E
    import r63_scene as H
    try:
        a = E.a3_inputs(i, e)
        t_e, T, Ps = a["t_e"], a["T"], a["Ps"]
        t_m = t_e + max(2, (T - t_e) // 2)
        xy = {b: v["p"][:T, :2] for b, v in Ps.items()}
        noedit = {b: u[0] for b, u in a["uvs"].items()}
        srcl = {b: noedit[b] for b in a["lab"]}

        def proj(pr):
            o = {}
            for b, q in pr.items():
                z = Ps[b]["p"][:T, 2].copy()
                z = np.where(np.isnan(z), np.nanmedian(z) if (~np.isnan(z)).any() else 0.0, z)
                p3 = np.concatenate([q, z[:, None]], 1)
                o[b] = np.where(np.isnan(q[:, :1]), np.nan, r61.project(np.nan_to_num(p3), a["w2c"][:T], a["f"], a["W"], a["H"])[0])
                o[b][:t_e] = noedit[b][:t_e]
            return o

        out = {"scene": e["scene"], "t_e": t_e, "t_m": t_m, "T": T, "cands": []}
        sc0 = windowed(E.Scene(xy, a["rw"], t_e, T), t_m)
        x_none, l1, _ = E.fit(sc0)
        rep = sc0.sim(sc0.params(x_none))
        out["cands"].append({"name": "none", "segs": 0, "fit_cm": round(l1 * 100, 2),
                             "forecast_px": round(r61.score(proj(rep), srcl, t_m, T) * 1280, 1)})
        HS = H.make_scene_cls()
        for s in H.SEEDS:
            segs, zones, nb, nz = H.geometry(e["scene"], s, a)
            sc = windowed(HS(xy, a["rw"], t_e, T, segs, zones), t_m)
            base = sc.x0()
            base[:sc.n0] = x_none[:sc.n0]
            sc.x0 = lambda base=base: base.copy()
            x, l1, _ = E.fit(sc, maxfev=3000)
            rep = sc.sim(sc.params(x))
            out["cands"].append({"name": f"seed{s}", "segs": len(segs), "zones": len(zones), "fit_cm": round(l1 * 100, 2),
                                 "forecast_px": round(r61.score(proj(rep), srcl, t_m, T) * 1280, 1)})
        return i, out
    except Exception as ex:  # noqa: BLE001
        import traceback
        return i, {"scene": e["scene"], "error": repr(ex)[:300], "tb": traceback.format_exc()[-800:]}


def summary():
    import r61
    rows = json.load(open(O / "holdout_rows.json"))
    Hh = json.load(open(R / "runs/r63/eng_h.json"))
    E62 = json.load(open(R / "runs/r62/engine.json"))
    lad = json.load(open(R / "runs/r61/ladder.json"))
    dev = [("ball_box_rebound", "soft_push"), ("dining", "heavy_cup"), ("air_hockey", "grippy"), ("air_hockey", "soft_push"),
           ("bowling", "light_ball"), ("table_marble", "soft_push"), ("toy_car", "soft_push"), ("dining", "soft_push")]
    isdev = lambda i: any(s in i.split("__")[0] and c in i for s, c in dev)  # noqa: E731
    pick = {}
    for i, r in rows.items():
        if "error" in r or Hh.get(i, {}).get("EH3d") is None or E62.get(i, {}).get("E3d") is None:
            continue
        score = {"none": E62[i]["E3d"]}
        for s, ps in enumerate(Hh[i]["per_seed"]):
            if ps.get("EH3d") is not None:
                score[f"seed{s}"] = ps["EH3d"]
        c = [c for c in r["cands"] if c["name"] in score and c["forecast_px"] == c["forecast_px"]]
        best = min(x["forecast_px"] for x in c)
        tied = [x for x in c if x["forecast_px"] <= best + 0.5]
        p = min(tied, key=lambda x: (x["segs"], x["forecast_px"]))
        pick[i] = {"scene": r["scene"], "pick": p["name"], "EH3g2": score[p["name"]], "E3d": score["none"], "EH3d": Hh[i]["EH3d"],
                   "cands": {x["name"]: [x["forecast_px"], round(score[x["name"]], 3)] for x in c}}
    rng = np.random.default_rng(71)
    res = {"errors": sorted(i for i, r in rows.items() if "error" in r)}
    for sub, sel in (("all", lambda i: True), ("heldout", lambda i: not isdev(i)),
                     ("planar", lambda i: not lad[i].get("vertical")), ("vertical", lambda i: bool(lad[i].get("vertical")))):
        ids = [i for i in pick if sel(i)]
        m = lambda k: round(float(np.mean([pick[i][k] for i in ids])), 3)  # noqa: E731
        res[sub] = {"n": len(ids), "EH3g2": m("EH3g2"), "EH3d": m("EH3d"), "E3d": m("E3d"),
                    "picked_none": sum(pick[i]["pick"] == "none" for i in ids)}
        res[f"{sub}_EH3g2"] = r61.boot([pick[i]["EH3g2"] for i in ids], rng)
        res[f"{sub}_EH3g2-E3d"] = r61.boot([pick[i]["EH3g2"] - pick[i]["E3d"] for i in ids], rng)
    sc = {}
    for i, r in pick.items():
        sc.setdefault(r["scene"], []).append(r)
    res["by_scene"] = {k: {"n": len(v), "E3d": round(float(np.mean([x["E3d"] for x in v])), 2),
                           "EH3d": round(float(np.mean([x["EH3d"] for x in v])), 2),
                           "EH3g2": round(float(np.mean([x["EH3g2"] for x in v])), 2),
                           "picks": sorted({x["pick"] for x in v})} for k, v in sorted(sc.items())}
    json.dump(pick, open(O / "holdout_pick.json", "w"), indent=1)
    json.dump(res, open(O / "s71a2.json", "w"), indent=1)
    for k, v in res.items():
        print(k, v, flush=True)


def run():
    import r60
    only = sys.argv[2:]
    items = [(i, e) for i, e in r60.manifest().items() if e["edit_kind"] == "SET" and (not only or i in only)]
    rows = {}
    with Pool(int(os.environ.get("NPROC", "16"))) as pool:
        for i, r in pool.imap_unordered(item, items):
            rows[i] = r
            print(i, json.dumps({k: v for k, v in r.items() if k != "tb"})[:400], flush=True)
    if only:
        return
    O.mkdir(exist_ok=True)
    json.dump(rows, open(O / "holdout_rows.json", "w"), indent=1)
    summary()


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()
