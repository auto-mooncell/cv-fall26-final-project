"""Round 62 E: calibrated light 2D engine (pymunk) on the GT world ground plane, oracle-input ceiling (SET, track space).
Every body is a disc on the ground plane (x, y; radius as round 61 A3), starting from its GT state at t_e. Per body we fit
(initial velocity if it moves, Coulomb deceleration, restitution, log mass) so that the simulation replays the SOURCE from
t_e to T (Powell). Bodies at rest at t_e that start moving with no other body near them are scripted launches: held at
their source position until the launch frame, then released with a fitted velocity. The edit multiplies the target's
fitted parameter by the factor. Arms (labels = A2/A3 space, projected GT edit centres):
  E3   the edited simulation, projected with the source height and camera
  E3d  source + (edited simulation - calibrated replay)
  run [ids]   -> runs/r62/engine.json + summary in runs/r62/s62_engine.json
Run: env PYTHONPATH=/path/to/venvs/r62_pydeps:/path/to/venvs/cv_headless_pydeps cosmos25/bin/python"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
import r60  # noqa: E402
import r61  # noqa: E402

O = R / "runs/r62"
FPS, SUB, U = 24.0, 8, 100.0  # frames per second, substeps per frame, world metres -> cm


def a3_inputs(i, e):
    """Exactly round 61's A3 inputs: GT world xy, world radius, oracle target and factor, A2-space labels."""
    import tracks as TR
    t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
    Ps, w2c, f, W, H = r61.gt3d(Path("scenes") / e["scene"] / "cases" / e["source_case_id"])
    Pe, w2e, _, _, _ = r61.gt3d(Path("scenes") / e["scene"] / "cases" / e["case_id"])
    T = min(96, *(len(v["p"]) for v in Ps.values()))
    uvs = {b: r61.project(v["p"][:T], w2c[:T], f, W, H) for b, v in Ps.items()}
    uve = {b: r61.project(v["p"][:T], w2e[:T], f, W, H)[0] for b, v in Pe.items()}
    tgt = r61.oracle_target(e, Ps, Pe, t_e, cam=(w2c, f, W, H))
    prop, fac = r61.oracle_factor(e)
    lab = {b: uve[b].copy() for b in Ps if b in uve}
    case, _ = r60.load(e)
    if case is None:
        case, _ = r61.load_tracks_only(e)
    trk = {n: TR.fill(v["uv"])[:T] for n, v in case["inputs"].items() if n != TR.INS} if case else {}
    m = r61.match({b: u[0] for b, u in uvs.items()}, trk, t_e) if trk else {}
    inv = {g: n for n, g in m.items()}
    rpx = {}
    for b, (u, z) in uvs.items():
        sz = Ps[b]["size"]
        if b in inv and case is not None:
            rpx[b] = case["inputs"][inv[b]]["r"]
        elif sz:
            ok = ~np.isnan(z)
            rpx[b] = float(f * sz / np.median(z[ok])) if ok.any() else 10.0
        else:
            rpx[b] = 10.0
    dep = np.nanmedian(np.concatenate([u[1][t_e:t_e + 5] for u in uvs.values()]))
    rw = {}
    for b, v in Ps.items():
        r_ = v["size"]
        if not r_:
            ds = [np.nanmin(np.linalg.norm(v["p"][:T, :2] - o["p"][:T, :2], axis=1)) for c, o in Ps.items()
                  if c != b and (~np.isnan(o["p"][:T, 0])).any() and (~np.isnan(v["p"][:T, 0])).any()]
            ds = [x for x in ds if x == x]
            r_ = min(0.5 * min(ds), 3 * rpx[b] * dep / f) if ds else rpx[b] * dep / f
        rw[b] = float(r_)
    tg = [tgt] if isinstance(tgt, str) else list(tgt or [])
    return dict(t_e=t_e, T=T, Ps=Ps, w2c=w2c, f=f, W=W, H=H, uvs=uvs, lab=lab, tg=tg, prop=prop, fac=fac, rw=rw)


# ---------------------------------------------------------------- engine
class Scene:
    def __init__(self, xy, rw, t_e, T):
        """xy: {b: (T,2) world metres, source}; rw: {b: radius m}."""
        self.b = [b for b in xy if not np.isnan(xy[b][t_e, 0])]
        self.xy, self.rw, self.t_e, self.T = xy, rw, t_e, T
        v = {b: (xy[b][min(t_e + 1, T - 1)] - xy[b][t_e]) * FPS for b in self.b}
        sp = {b: np.nan_to_num(np.linalg.norm(np.diff(xy[b][t_e:T], axis=0), axis=1) * FPS) for b in self.b}
        self.launch = {}
        for b in self.b:
            if np.linalg.norm(np.nan_to_num(v[b])) > 0.02:
                self.launch[b] = (t_e, np.nan_to_num(v[b]))
                continue
            mv = np.nonzero(sp[b] > 0.05)[0]
            if not len(mv):
                continue
            t0 = t_e + int(mv[0])
            near = any(np.linalg.norm(xy[b][t0] - xy[o][t0]) < 2.5 * (rw[b] + rw[o]) for o in self.b
                       if o != b and not np.isnan(xy[o][t0, 0]))
            if not near:  # scripted launch, not a contact
                t1 = min(t0 + 2, T - 1)
                self.launch[b] = (t0, np.nan_to_num((xy[b][t1] - xy[b][t0]) / max(t1 - t0, 1) * FPS))
        # parameter vector layout: per body [log_decel, restitution, log_mass] (+ [vx, vy] if launched)
        self.lay, k = {}, 0
        for b in self.b:
            self.lay[b] = k
            k += 3 + (2 if b in self.launch else 0)
        self.n = k

    def x0(self):
        x = np.zeros(self.n)
        for b in self.b:
            k = self.lay[b]
            x[k:k + 3] = (np.log(0.3), 0.6, 0.0)
            if b in self.launch:
                x[k + 3:k + 5] = self.launch[b][1]
        return x

    def params(self, x):
        P = {}
        for b in self.b:
            k = self.lay[b]
            P[b] = {"decel": float(np.exp(np.clip(x[k], -8, 3))), "e": float(np.clip(x[k + 1], 0, 1)),
                    "m": float(np.exp(np.clip(x[k + 2], -4, 4))),
                    "v0": np.array(x[k + 3:k + 5]) if b in self.launch else None}
        return P

    def sim(self, P, removed=()):
        import pymunk
        sp = pymunk.Space()
        sp.collision_slop = 0.01
        bod = {}
        for b in self.b:
            if b in removed:  # round 68 DELETE: the target never exists in the edited clip (applies from t_e)
                continue
            body = pymunk.Body(P[b]["m"], float("inf"))
            body.position = tuple((self.xy[b][self.t_e] * U).tolist())
            c = pymunk.Circle(body, self.rw[b] * U)
            c.elasticity, c.friction = P[b]["e"], 0.0
            sp.add(body, c)
            bod[b] = body
        out = {b: np.full((self.T, 2), np.nan) for b in self.b if b in bod}
        for b in out:
            out[b][self.t_e] = self.xy[b][self.t_e]
        dt = 1.0 / FPS / SUB
        for t in range(self.t_e, self.T - 1):
            for b in bod:
                if b in self.launch and self.launch[b][0] > t:  # held until its scripted launch
                    bod[b].position = tuple((self.xy[b][t] * U).tolist())
                    bod[b].velocity = (0.0, 0.0)
                elif b in self.launch and self.launch[b][0] == t:
                    bod[b].velocity = tuple((P[b]["v0"] * U).tolist())
            for _ in range(SUB):
                sp.step(dt)
                for b in bod:
                    v = np.array(bod[b].velocity)
                    s = np.linalg.norm(v)
                    if s > 0:
                        bod[b].velocity = tuple((v * max(0.0, 1 - P[b]["decel"] * U * dt / s)).tolist())
            for b in bod:
                out[b][t + 1] = np.array(bod[b].position) / U
        return out

    def loss(self, x):
        o = self.sim(self.params(x))
        err = [np.nanmean(np.linalg.norm(o[b][self.t_e:self.T] - self.xy[b][self.t_e:self.T], axis=1)) for b in self.b]
        err = [v for v in err if v == v]
        return float(np.mean(err)) if err else 0.0


def fit(sc, maxfev=2500):
    from scipy.optimize import minimize
    x0 = sc.x0()
    best = minimize(sc.loss, x0, method="Powell", options={"maxfev": maxfev, "xtol": 1e-3, "ftol": 1e-5})
    return best.x, float(best.fun), float(sc.loss(x0))


def edit_params(P, tg, prop, fac):
    Q = {b: dict(v) for b, v in P.items()}
    for b in tg:
        if b not in Q:
            continue
        if prop == "mass":
            Q[b]["m"] *= fac
        elif prop == "friction":
            Q[b]["decel"] *= fac
        elif prop == "restitution":
            Q[b]["e"] = min(1.0, Q[b]["e"] * fac)
        elif prop == "initial_velocity" and Q[b]["v0"] is not None:
            Q[b]["v0"] = Q[b]["v0"] * fac
    return Q


def item(args):
    i, e = args
    try:
        a = a3_inputs(i, e)
        t_e, T, Ps = a["t_e"], a["T"], a["Ps"]
        xy = {b: v["p"][:T, :2] for b, v in Ps.items()}
        sc = Scene(xy, a["rw"], t_e, T)
        x, l1, l0 = fit(sc)
        P = sc.params(x)
        rep = sc.sim(P)
        ed = sc.sim(edit_params(P, a["tg"], a["prop"], a["fac"] or 1.0))

        def proj(pr):
            o = {}
            for b, q in pr.items():
                z = Ps[b]["p"][:T, 2].copy()
                z = np.where(np.isnan(z), np.nanmedian(z) if (~np.isnan(z)).any() else 0.0, z)
                p3 = np.concatenate([q, z[:, None]], 1)
                o[b] = np.where(np.isnan(q[:, :1]), np.nan, r61.project(np.nan_to_num(p3), a["w2c"][:T], a["f"], a["W"], a["H"])[0])
            return o
        noedit = {b: u[0] for b, u in a["uvs"].items()}
        src = {b: xy[b] for b in sc.b}
        ped, prep = proj(ed), proj(rep)
        # keep the source before t_e
        for d in (ped, prep):
            for b in d:
                d[b][:t_e] = noedit[b][:t_e]
        e3d = proj(r61.dlt(src, ed, rep))
        for b in e3d:
            e3d[b][:t_e] = noedit[b][:t_e]
        lab = a["lab"]
        srcl = {b: noedit[b] for b in lab}
        return i, {"scene": e["scene"], "prop": a["prop"], "factor": a["fac"], "target": a["tg"],
                   "E3": r61.tpes(ped, noedit, lab, t_e, T), "E3d": r61.tpes(e3d, noedit, lab, t_e, T),
                   "E_replay": r61.tpes(prep, noedit, lab, t_e, T),
                   "replay_err_px": round(r61.score(prep, srcl, t_e, T) * 1280, 1),
                   "edit_px": round(r61.score(noedit, lab, t_e, T) * 1280, 1),
                   "fit_cm": [round(l0 * 100, 2), round(l1 * 100, 2)], "launch": sorted(sc.launch),
                   "params": {b: {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if v is not None else None))
                                  for k, v in p.items()} for b, p in P.items()}}
    except Exception as ex:  # noqa: BLE001
        import traceback
        return i, {"scene": e["scene"], "error": repr(ex)[:300], "tb": traceback.format_exc()[-800:]}


def item_del(args):
    """Round 68: DELETE with the calibrated engine. Fit on the source exactly as E3 (all bodies), then simulate with the
    oracle target removed from t_e. ED3 = that simulation; ED3d = source + (simulation without target - calibrated replay).
    Labels = projected GT edit centres of the remaining bodies (A2 space; the target is not scored)."""
    i, e = args
    try:
        a = a3_inputs(i, e)
        t_e, T, Ps = a["t_e"], a["T"], a["Ps"]
        xy = {b: v["p"][:T, :2] for b, v in Ps.items()}
        sc = Scene(xy, a["rw"], t_e, T)
        x, l1, l0 = fit(sc)
        P = sc.params(x)
        rep = sc.sim(P)
        ed = sc.sim(P, removed=set(a["tg"]))

        def proj(pr):
            o = {}
            for b, q in pr.items():
                z = Ps[b]["p"][:T, 2].copy()
                z = np.where(np.isnan(z), np.nanmedian(z) if (~np.isnan(z)).any() else 0.0, z)
                p3 = np.concatenate([q, z[:, None]], 1)
                o[b] = np.where(np.isnan(q[:, :1]), np.nan, r61.project(np.nan_to_num(p3), a["w2c"][:T], a["f"], a["W"], a["H"])[0])
            return o
        noedit = {b: u[0] for b, u in a["uvs"].items()}
        src = {b: xy[b] for b in sc.b}
        ped, prep = proj(ed), proj(rep)
        e3d = proj(r61.dlt(src, ed, rep))
        for d in (ped, prep, e3d):
            for b in d:
                d[b][:t_e] = noedit[b][:t_e]
        lab = a["lab"]
        srcl = {b: noedit[b] for b in lab}
        return i, {"scene": e["scene"], "target": a["tg"], "ED3": r61.tpes(ped, noedit, lab, t_e, T),
                   "ED3d": r61.tpes(e3d, noedit, lab, t_e, T), "replay_err_px": round(r61.score(prep, srcl, t_e, T) * 1280, 1),
                   "edit_px": round(r61.score(noedit, lab, t_e, T) * 1280, 1), "fit_cm": [round(l0 * 100, 2), round(l1 * 100, 2)],
                   "launch": sorted(sc.launch)}
    except Exception as ex:  # noqa: BLE001
        import traceback
        return i, {"scene": e["scene"], "error": repr(ex)[:300], "tb": traceback.format_exc()[-800:]}


def rundel():
    O68 = R / "runs/r68"
    O68.mkdir(parents=True, exist_ok=True)
    only = sys.argv[2:]
    items = [(i, e) for i, e in r60.manifest().items() if e["edit_kind"] == "DELETE" and (not only or i in only)]
    rows = {}
    with Pool(int(__import__("os").environ.get("NPROC", "16"))) as pool:
        for i, r in pool.imap_unordered(item_del, items):
            rows[i] = r
            print(i, {k: v for k, v in r.items() if k != "tb"}, flush=True)
    if only:
        return
    json.dump(rows, open(O68 / "engine_delete.json", "w"), indent=1)
    lad = json.load(open(R / "runs/r61/ladder.json"))
    rng = np.random.default_rng(68)
    res = {"errors": sorted(i for i, r in rows.items() if "error" in r)}
    for sub, sel in (("all", lambda i: True), ("planar", lambda i: not lad.get(i, {}).get("vertical")),
                     ("vertical", lambda i: bool(lad.get(i, {}).get("vertical")))):
        ids = [i for i, r in rows.items() if r.get("ED3d") is not None and r.get("ED3") is not None and sel(i)]
        if not ids:
            continue
        res[sub] = {"n": len(ids), "ED3": round(float(np.mean([rows[i]["ED3"] for i in ids])), 3),
                    "ED3d": round(float(np.mean([rows[i]["ED3d"] for i in ids])), 3)}
        for a_ in ("A0", "A2", "A3"):
            v = [lad[i][a_] for i in ids if lad.get(i, {}).get(a_) is not None]
            if v:
                res[sub][a_] = round(float(np.mean(v)), 3)
        res[f"{sub}_ED3d"] = r61.boot([rows[i]["ED3d"] for i in ids], rng)
        res[f"{sub}_ED3"] = r61.boot([rows[i]["ED3"] for i in ids], rng)
    ok = [r for r in rows.values() if "error" not in r and r.get("edit_px")]
    res["replay"] = {"n": len(ok), "replay_err_px_median": float(np.median([r["replay_err_px"] for r in ok])),
                     "edit_px_median": float(np.median([r["edit_px"] for r in ok]))}
    for k, v in res.items():
        print(k, v, flush=True)
    json.dump(res, open(O68 / "s68.json", "w"), indent=1)


def run():
    O.mkdir(parents=True, exist_ok=True)
    only = sys.argv[2:]
    items = [(i, e) for i, e in r60.manifest().items() if e["edit_kind"] == "SET" and (not only or i in only)]
    rows = {}
    with Pool(int(__import__("os").environ.get("NPROC", "16"))) as pool:
        for i, r in pool.imap_unordered(item, items):
            rows[i] = r
            print(i, {k: v for k, v in r.items() if k not in ("params", "tb")}, flush=True)
    if only:
        return
    json.dump(rows, open(O / "engine.json", "w"), indent=1)
    summary(rows)


def summary(rows=None):
    rows = rows or json.load(open(O / "engine.json"))
    lad = json.load(open(R / "runs/r61/ladder.json"))
    rng = np.random.default_rng(62)
    res = {"errors": sorted(i for i, r in rows.items() if "error" in r)}
    dev = [("ball_box_rebound", "soft_push"), ("dining", "heavy_cup"), ("air_hockey", "grippy"), ("air_hockey", "soft_push"),
           ("bowling", "light_ball"), ("table_marble", "soft_push"), ("toy_car", "soft_push"), ("dining", "soft_push")]
    isdev = lambda i: any(s in i.split("__")[0] and c in i for s, c in dev)  # noqa: E731
    for sub, sel in (("all", lambda i: True), ("heldout", lambda i: not isdev(i)),
                     ("planar", lambda i: not lad[i].get("vertical")), ("vertical", lambda i: bool(lad[i].get("vertical")))):
        ids = [i for i, r in rows.items() if "error" not in r and r.get("E3") is not None and r.get("E3d") is not None
               and i in lad and lad[i].get("A3d") is not None and sel(i)]
        if not ids:
            continue
        res[sub] = {"n": len(ids), "E3": round(float(np.mean([rows[i]["E3"] for i in ids])), 3),
                    "E3d": round(float(np.mean([rows[i]["E3d"] for i in ids])), 3),
                    "E_replay": round(float(np.mean([rows[i]["E_replay"] for i in ids])), 3),
                    "A3": round(float(np.mean([lad[i]["A3"] for i in ids])), 3),
                    "A3d": round(float(np.mean([lad[i]["A3d"] for i in ids])), 3)}
        res[f"{sub}_E3d-A3d"] = r61.boot([rows[i]["E3d"] - lad[i]["A3d"] for i in ids], rng)
        res[f"{sub}_E3d"] = r61.boot([rows[i]["E3d"] for i in ids], rng)
    ok = [r for r in rows.values() if "error" not in r and r.get("edit_px")]
    res["replay"] = {"n": len(ok), "replay_err_px_median": float(np.median([r["replay_err_px"] for r in ok])),
                     "edit_px_median": float(np.median([r["edit_px"] for r in ok])),
                     "r61_replay_err_px_median": 69.0}
    pp = {}
    for i, r in rows.items():
        if "error" not in r and r.get("E3d") is not None:
            pp.setdefault(r["prop"], []).append((r["E3"], r["E3d"]))
    res["by_prop"] = {k: {"n": len(v), "E3": round(float(np.mean([x[0] for x in v])), 3), "E3d": round(float(np.mean([x[1] for x in v])), 3)}
                      for k, v in sorted(pp.items())}
    for k, v in res.items():
        print(k, v, flush=True)
    json.dump(res, open(O / "s62_engine.json", "w"), indent=1)


if __name__ == "__main__":
    {"run": run, "summary": summary, "rundel": rundel}[sys.argv[1]]()
