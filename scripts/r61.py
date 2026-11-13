"""Round 61: where does round 60's path predictor lose? Oracle-substitution ladder in track space (no render, CPU).
Each arm swaps one input of the round-60 predictor (src/track_physics2d.py, op set/delete) for its ground truth:
  A0  round 60 as run (tracker tracks, resolved target, image plane)               runs/r60/pred
  A1  + oracle grounding: the instruction's target body and factor (from the GT)    tracker tracks, image plane
  A2  + oracle 2D tracks: projected GT source centres replace the tracker tracks     image plane
  A3  + oracle depth: the same physics on the GT world ground plane (x, y), projected back with the GT camera
A3 - A2 is the value of depth alone (perfect lift), the question the user asked; A1 - A0 and A2 - A1 are the other causes.
Labels: A0/A1 vs the tracker's GT-video tracks (round 60's track-PES); A2/A3 vs projected GT edited centres (all
bodies present in both clips, deleted target excluded from t_e). Per item also: `vertical` (a body's height changes by
more than half its size after t_e in the GT edit: falls, bounces, tumbles), which no ground-plane lift can model.
  check            projection sanity: projected GT source centres vs tracker source tracks (median px per scene)
  ladder [ids]     -> runs/r61/ladder.json, runs/r61/s61.json
Run with cosmos25 + cv (CPU)."""
import json
import re
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
import r60  # noqa: E402

BM = r60.BM
O = R / "runs/r61"


# ---------------------------------------------------------------- GT 3D
def gt3d(case_dir):
    """{name: {"p": (T,3) world centre (nan when absent), "size": metres or None}}, world->camera (T,4,4), f px, W, H."""
    d = json.load(open(BM / case_dir / "ground_truth_transforms.json"))
    meta = d.get("objects", {})
    cam = d.get("camera", {})
    W, H = (cam.get("resolution") or [1280, 720])[:2]
    f = float(cam.get("lens_mm", 35.0)) / float(cam.get("sensor_width_mm", 36.0)) * W
    names, P, w2c = {}, {}, []

    def size_of(name, group=None, idx=None):
        m = meta.get(name)
        if m is None and group is not None and isinstance(meta.get(group), list) and idx is not None and idx < len(meta[group]):
            m = meta[group][idx]
        if not isinstance(m, dict):
            return None
        for k in ("radius", "radius_m_scene_units"):
            if k in m:
                return float(m[k])
        if "height_m_scene_units" in m:
            return float(m["height_m_scene_units"]) / 2
        if "half_extent" in m:
            he = m["half_extent"]
            return float(np.max(he)) if isinstance(he, list) else float(he)
        if "dimensions_scene_units" in m:
            return float(np.max(m["dimensions_scene_units"])) / 2
        return None

    T = len(d["frames"])
    for t, fr in enumerate(d["frames"]):
        if "camera_world_to_camera_matrix" in fr:
            w2c.append(np.array(fr["camera_world_to_camera_matrix"], np.float64))
        else:
            w2c.append(np.linalg.inv(np.array(fr["camera_matrix_world"], np.float64)))
        bodies = []
        for k, v in fr.items():
            if isinstance(v, dict) and "matrix_world" in v:
                bodies.append((k, v["matrix_world"], v.get("present", True), size_of(k)))
            elif k.endswith("_matrix_world") and k != "camera_matrix_world":
                n = k[: -len("_matrix_world")]
                bodies.append((n, v, fr.get(f"{n}_present", True), size_of(n)))
            elif isinstance(v, list) and v and isinstance(v[0], dict) and "matrix_world" in v[0]:
                grp = meta.get(k) if isinstance(meta.get(k), list) else None
                for i, b in enumerate(v):
                    if "matrix_world" not in b:  # removed body (DELETE edits)
                        continue
                    n = (grp[i].get("object_name") if grp and i < len(grp) else None) or f"{k}_{i}"
                    bodies.append((n, b["matrix_world"], b.get("present", True) and b.get("active", True), size_of(None, k, i)))
                    names.setdefault(n, k)
        for n, mw, pres, sz in bodies:
            if n not in P:
                P[n] = {"p": np.full((T, 3), np.nan), "size": sz, "group": names.get(n)}
            if pres:
                P[n]["p"][t] = np.array(mw, np.float64)[:3, 3]
    return P, np.stack(w2c), f, W, H


def project(p, w2c, f, W, H):
    """world (T,3) -> pixel (T,2) and depth (T,). Blender camera: looks down -Z, +Y up."""
    ph = np.concatenate([p, np.ones((len(p), 1))], 1)
    c = np.einsum("tij,tj->ti", w2c, ph)[:, :3]
    z = -c[:, 2]
    uv = np.stack([W / 2 + f * c[:, 0] / z, H / 2 - f * c[:, 1] / z], 1)
    return uv, z


def match(gt_uv, trk, t):
    """tracker name -> GT body name, greedy nearest at frame t (then any frame both are visible)."""
    pairs = []
    for n, uv in trk.items():
        for g, q in gt_uv.items():
            ok = ~np.isnan(uv[:, 0]) & ~np.isnan(q[:, 0])
            if not ok.any():
                continue
            tt = t if ok[t] else int(np.nonzero(ok)[0][0])
            pairs.append((float(np.linalg.norm(uv[tt] - q[tt])), n, g))
    out, used = {}, set()
    for dist, n, g in sorted(pairs):
        if n in out or g in used or dist > 80:
            continue
        out[n] = g
        used.add(g)
    return out


# ---------------------------------------------------------------- oracle grounding
# object_id -> GT body, read off the benchmark's own parameter diffs (mallet_masses.0 = blue, ...; removed bodies) and
# names; curling stones by colour (no parameter names the colour). Verified 2026-11-13 against every non-ADD edit.
ORACLE = {
    "air_hockey_chain": {"blue_mallet": "mallet_0", "red_mallet": "mallet_1", "white_mallet": "mallet_2"},
    "ramp_collision": {"red_ball": "falling_marble", "blue_marble": "stationary_marble_0", "yellow_marble": "stationary_marble_1"},
    "domino_chain": {f"domino_{k}": f"domino_00{k - 1}" for k in range(1, 5)},
    "table_drop_collision": {"rolling_ball": "ball_a", "target_ball": "ball_b"},
    "table_marble_collision": {"big_marble": "ball_a", "small_marble": "ball_b"},
    "toy_car_ball": {"toy_car": "car", "toy_ball": "ball"},
    "twin_ramp_collision": {"purple_ball": "ball_a", "yellow_ball": "ball_b"},
    "tennis_flight": {"ball": "tennis_ball"},
    "bowling": {"pins": ["bowling_pin_0", "bowling_pin_1", "bowling_pin_2"]},
    "curling_collision": {"stones": ["stone_0", "stone_1"]},
}


def curling_colour(e, Psrc, w2c, f, W, H):
    """red_stone / yellow_stone -> stone_k by the source video's colour at the projected centre on frame 0."""
    import av
    with av.open(str(BM / e["source_video"])) as c:
        img = next(c.decode(video=0)).to_ndarray(format="rgb24").astype(float)
    col = {}
    for b in ("stone_0", "stone_1"):
        u = project(Psrc[b]["p"][:1], w2c[:1], f, W, H)[0][0]
        x, y = int(u[0]), int(u[1])
        px = img[max(y - 4, 0):y + 5, max(x - 4, 0):x + 5].reshape(-1, 3).mean(0)
        col[b] = px
    red = max(col, key=lambda b: col[b][0] - col[b][1])  # red: R >> G; yellow: R ~ G
    return {"red_stone": red, "yellow_stone": [b for b in col if b != red][0]}


def oracle_target(e, Psrc, Pedt, t_e, cam=None):
    """GT body(ies) the instruction names: the ORACLE table, else the body name itself."""
    oid = (e.get("object_id") or "").lower()
    tab = dict(ORACLE.get(e["scene"], {}))
    if e["scene"] == "curling_collision" and cam is not None:
        tab.update(curling_colour(e, Psrc, *cam))
    if oid in tab:
        return tab[oid]
    if oid in Psrc:
        return oid
    raise KeyError(f"no oracle body for {e['scene']} {oid} among {sorted(Psrc)}")


def oracle_target_old(e, Psrc, Pedt, t_e):
    oid = (e.get("object_id") or "").lower()
    bodies = list(Psrc)
    hit = [b for b in bodies if oid and (oid == b.lower() or oid in b.lower() or b.lower() in oid)]
    if len(hit) == 1:
        return hit[0]
    grp = [b for b in bodies if Psrc[b]["group"] and oid.rstrip("s") in Psrc[b]["group"]]
    if oid.endswith("s") and grp:
        return grp
    # first divergence (ties: largest late divergence)
    best, bt = None, 10 ** 9
    for b in bodies:
        if b not in Pedt:
            continue
        a, c = Psrc[b]["p"], Pedt[b]["p"]
        dd = np.linalg.norm(np.nan_to_num(a - c), axis=1)
        dd[:t_e] = 0
        sz = Psrc[b]["size"] or 0.05
        k = np.nonzero(dd > 0.25 * sz)[0]
        gone = np.isnan(c[t_e:, 0]).any() and not np.isnan(a[t_e:, 0]).all()
        if e["edit_kind"] == "DELETE" and gone:
            return b
        if len(k) and k[0] < bt:
            best, bt = b, k[0]
    return best


def oracle_factor(e):
    m = re.search(r"SET\s+\S+\.(\w+)\s+TIMES\s+([0-9.]+)", e["edit_dsl"])
    if m:
        return m.group(1), float(m.group(2))
    prop = e.get("property")
    for k, v in (e.get("physics_diff") or {}).items():
        if isinstance(v, dict) and "from" in v and "to" in v and v["from"]:
            return prop, float(v["to"]) / float(v["from"])
    return prop, None


# ---------------------------------------------------------------- one item
def dlt(src, pe, prr):
    """Round 61b residual prediction: source + (simulation with the edit - the same simulation without it). The
    simulator's own replay error cancels; only the change the edit makes is kept."""
    out = {}
    for k, s_ in src.items():
        if k not in pe:
            continue
        d = np.nan_to_num(pe[k] - prr.get(k, pe[k]))
        out[k] = np.where(np.isnan(pe[k][:, :1]), np.nan, s_ + d)
    return out


def set_pair(inp, t_e, T):
    """(prediction with the edit, the same simulation with factor 1)."""
    import track_physics2d as PH
    import tracks as TR
    rep = dict(inp)
    rep[TR.INS] = dict(inp[TR.INS], factor=1.0)
    return PH.predict(inp, t_e, T), PH.predict(rep, t_e, T)


def score(pred, lab, t_e, T, W=1280):
    errs = []
    for k, g in lab.items():
        if k not in pred:
            continue
        p, q = pred[k][t_e:T], g[t_e:T]
        ok = ~np.isnan(q[:, 0]) & ~np.isnan(p[:, 0])
        if ok.any():
            errs.append(float(np.linalg.norm(p[ok] - q[ok], axis=1).mean()))
    return float(np.mean(errs)) / W if errs else float("nan")


def tpes(pred, noedit, lab, t_e, T):
    a, b = score(pred, lab, t_e, T), score(noedit, lab, t_e, T)
    if a != a or b != b:
        return None
    return round(max(-1.0, 1 - a / max(b, 1e-9)), 3)


def item(i, e):
    import track_physics2d as PH
    import tracks as TR
    out = {"kind": e["edit_kind"], "prop": e.get("property"), "scene": e["scene"]}
    t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
    Ps, w2c, f, W, H = gt3d(Path("scenes") / e["scene"] / "cases" / e["source_case_id"])
    Pe, w2e, _, _, _ = gt3d(Path("scenes") / e["scene"] / "cases" / e["case_id"])
    T = min(96, *(len(v["p"]) for v in Ps.values()))
    uvs = {b: project(v["p"][:T], w2c[:T], f, W, H) for b, v in Ps.items()}
    uve = {b: project(v["p"][:T], w2e[:T], f, W, H)[0] for b, v in Pe.items()}
    tgt = oracle_target(e, Ps, Pe, t_e, cam=(w2c, f, W, H))
    prop, fac = oracle_factor(e) if e["edit_kind"] == "SET" else (None, None)
    out.update(t_e=t_e, oracle_target=tgt, factor=fac)
    # vertical: a body's height changes by more than half its size after t_e in the GT edit
    vert = False
    for b, v in Pe.items():
        z = v["p"][t_e:T, 2]
        z = z[~np.isnan(z)]
        sz = v["size"] or (Ps.get(b, v)["size"]) or 0.05
        if len(z) > 2 and np.ptp(z) > 0.5 * sz:
            vert = True
    out["vertical"] = vert
    # ---- labels in projected space (A2/A3)
    lab = {b: uve[b].copy() for b in Ps if b in uve}
    tg_list = [tgt] if isinstance(tgt, str) else list(tgt or [])
    if e["edit_kind"] == "DELETE":
        for b in tg_list:
            lab.pop(b, None)
    # ---- tracker side (A0/A1)
    case, why = r60.load(e)
    r60_set = case is not None and e["edit_kind"] == "SET"
    if case is None:  # round 60 skipped it (unresolved / unparsed): A0 = no edit; A1 needs the tracks anyway
        case, _ = load_tracks_only(e)
    trk = {n: TR.fill(v["uv"])[:T] for n, v in case["inputs"].items() if n != TR.INS} if case else {}
    m = match({b: u[0] for b, u in uvs.items()}, trk, t_e) if trk else {}
    inv = {g: n for n, g in m.items()}
    if case is not None and case.get("gt"):
        noedit_t = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
        p0 = R / "runs/r60/pred" / f"{i}.npz"
        if p0.exists():
            z = np.load(p0)
            out["A0"] = tpes({k: z[k] for k in z.files}, noedit_t, case["gt"], t_e, T)
        else:
            out["A0"] = tpes(noedit_t, noedit_t, case["gt"], t_e, T)
        if e["edit_kind"] == "SET":  # 61b: residual version of the non-oracle method
            if r60_set:
                pe, prr = set_pair(case["inputs"], t_e, T)
                out["A0d"] = tpes(dlt(noedit_t, pe, prr), noedit_t, case["gt"], t_e, T)
            else:
                out["A0d"] = out["A0"]
        # A1: oracle target / factor on tracker tracks
        tt = [inv[b] for b in tg_list if b in inv]
        if tt:
            inp = {k: v for k, v in case["inputs"].items() if k != TR.INS}
            if e["edit_kind"] == "DELETE":
                inp[TR.INS] = {"op": "delete", "target": tt[0], "discs": []}
            else:
                inp[TR.INS] = {"op": "set", "target": tt if len(tt) > 1 else tt[0], "prop": prop, "factor": fac or 1.0, "discs": []}
            gt1 = dict(case["gt"])
            if e["edit_kind"] == "DELETE" and tt[0] in gt1:
                gt1[tt[0]] = gt1[tt[0]].copy()
                gt1[tt[0]][t_e:] = np.nan
            out["A1"] = tpes(PH.predict(inp, t_e, T), noedit_t, gt1, t_e, T)
            if e["edit_kind"] == "SET":
                pe, prr = set_pair(inp, t_e, T)
                out["A1d"] = tpes(dlt(noedit_t, pe, prr), noedit_t, gt1, t_e, T)
        else:
            out["A1"] = out["A0"] if False else tpes(noedit_t, noedit_t, case["gt"], t_e, T)
            out["A1_note"] = "target body has no tracker track: no edit"
            if e["edit_kind"] == "SET":
                out["A1d"] = out["A1"]
    # ---- A2: projected GT source centres, image plane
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
    noedit2 = {b: u[0] for b, u in uvs.items()}
    ins = None
    if tg_list:
        if e["edit_kind"] == "DELETE":
            ins = {"op": "delete", "target": tg_list[0], "discs": []}
        else:
            ins = {"op": "set", "target": tg_list if len(tg_list) > 1 else tg_list[0], "prop": prop, "factor": fac or 1.0, "discs": []}
    if ins is None:
        out["A2"] = out["A3"] = tpes(noedit2, noedit2, lab, t_e, T)
        out["A23_note"] = "no oracle target"
        return out
    inp2 = {b: {"uv": u[0].astype(np.float32), "r": rpx[b]} for b, u in uvs.items()}
    inp2[TR.INS] = ins
    out["A2"] = tpes(PH.predict(inp2, t_e, T), noedit2, lab, t_e, T)
    if e["edit_kind"] == "SET":  # post-hoc diagnostic: the same simulation with factor 1 (should replay the source)
        rep = dict(inp2)
        rep[TR.INS] = dict(ins, factor=1.0)
        prr = PH.predict(rep, t_e, T)
        srcl = {b: noedit2[b] for b in lab}
        out["replay_err_px"] = round(score(prr, srcl, t_e, T) * 1280, 1)  # sim error with no edit, vs the source
        out["edit_px"] = round(score(noedit2, lab, t_e, T) * 1280, 1)  # how far the GT edit moves things
        out["A2_replay"] = tpes(prr, noedit2, lab, t_e, T)
        out["A2d"] = tpes(dlt(noedit2, PH.predict(inp2, t_e, T), prr), noedit2, lab, t_e, T)
    # ---- A3: GT world ground plane (x, y) scaled to image-like units, height and camera from the source frame
    dep = np.nanmedian(np.concatenate([u[1][t_e:t_e + 5] for u in uvs.values()]))
    s = f / max(dep, 1e-6)
    inp3 = {}
    for b, v in Ps.items():
        xy = v["p"][:T, :2] * s
        rw = v["size"]
        if not rw:  # no size in the GT metadata: half the closest centre distance to another body in the source
            # (bodies that touch); the image-area radius is foreshortened along depth and misses contacts on the plane
            ds = [np.nanmin(np.linalg.norm(v["p"][:T, :2] - o["p"][:T, :2], axis=1)) for c, o in Ps.items()
                  if c != b and (~np.isnan(o["p"][:T, 0])).any() and (~np.isnan(v["p"][:T, 0])).any()]
            ds = [x for x in ds if x == x]
            rw = min(0.5 * min(ds), 3 * rpx[b] * dep / f) if ds else rpx[b] * dep / f
        inp3[b] = {"uv": xy.astype(np.float32), "r": float(rw * s)}
    inp3[TR.INS] = ins
    pr3 = PH.predict(inp3, t_e, T)

    def proj(pr):
        o = {}
        for b, xy in pr.items():
            if b not in Ps:
                continue
            z = Ps[b]["p"][:T, 2].copy()
            z = np.where(np.isnan(z), np.nanmedian(z) if (~np.isnan(z)).any() else 0.0, z)
            p3 = np.concatenate([xy / s, z[:, None]], 1)
            o[b] = np.where(np.isnan(xy[:, :1]), np.nan, project(np.nan_to_num(p3), w2c[:T], f, W, H)[0])
        return o
    out["A3"] = tpes(proj(pr3), noedit2, lab, t_e, T)
    if e["edit_kind"] == "SET":
        rep3 = dict(inp3)
        rep3[TR.INS] = dict(ins, factor=1.0)
        src3 = {b: v["uv"].astype(np.float64) for b, v in inp3.items() if b != TR.INS}
        out["A3d"] = tpes(proj(dlt(src3, pr3, PH.predict(rep3, t_e, T))), noedit2, lab, t_e, T)
    out["mapped"] = m
    return out


def load_tracks_only(e):
    """Round 60's load without the target / instruction parse (for items it skipped)."""
    import oracle_sprites as OS
    import tracks as TR
    gts = sorted(OS.CACHE.glob(f"{e['scene']}__{e['case_id']}__*.v2.npz"))
    key = gts[0].name.split("__")[-1] if gts else None
    sf = OS.CACHE / f"{e['scene']}__SRC__{e['source_case_id']}__{key}" if key else None
    if sf is None or not sf.exists():
        c = sorted(OS.CACHE.glob(f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz"),
                   key=lambda f: -len({k.split("__")[0] for k in np.load(f).files}))
        if not c:
            return None, "no source tracks"
        sf = c[0]
    st = TR.dedupe(OS.tracks(sf))
    inputs = {n: {"uv": TR._nan_uv(st[n]), "r": TR._radius(st[n]["area"])} for n in st if (st[n]["area"] > 0).any()}
    t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
    case = {"e": e, "t_e": t_e, "T": len(next(iter(st.values()))["uv"]), "W": 1280, "H": 720, "src_raw": st, "inputs": inputs}
    if gts:
        gt = TR.dedupe(OS.tracks(gts[0]))
        pair = OS.match(gt, st, f=t_e)
        case["gt"] = {s: TR._nan_uv(gt[g]) for g, s in pair.items() if s is not None and s in inputs}
    return case, None


# ---------------------------------------------------------------- commands
def check():
    import tracks as TR
    seen = set()
    for i, e in r60.manifest().items():
        if e["scene"] in seen:
            continue
        seen.add(e["scene"])
        Ps, w2c, f, W, H = gt3d(Path("scenes") / e["scene"] / "cases" / e["source_case_id"])
        case, _ = load_tracks_only(e)
        T = 96
        uvs = {b: project(v["p"][:T], w2c[:T], f, W, H)[0] for b, v in Ps.items()}
        trk = {n: TR.fill(v["uv"])[:T] for n, v in case["inputs"].items()} if case else {}
        m = match(uvs, trk, 0)
        d = {n: round(float(np.nanmedian(np.linalg.norm(trk[n] - uvs[g], axis=1))), 1) for n, g in m.items()}
        inb = {b: bool(((u[:, 0] > 0) & (u[:, 0] < W) & (u[:, 1] > 0) & (u[:, 1] < H)).mean() > 0.5) for b, u in uvs.items()}
        print(e["scene"], "bodies", len(Ps), "in-frame", sum(inb.values()), "tracks", len(trk), "matched", d, flush=True)


def ladder():
    O.mkdir(parents=True, exist_ok=True)
    only = sys.argv[2:]
    rows = {}
    for i, e in r60.manifest().items():
        if e["edit_kind"] == "ADD" or (only and i not in only):
            continue
        try:
            rows[i] = item(i, e)
        except Exception as ex:  # noqa: BLE001
            rows[i] = {"kind": e["edit_kind"], "prop": e.get("property"), "scene": e["scene"], "error": repr(ex)[:300]}
        print(i, {k: v for k, v in rows[i].items() if k != "mapped"}, flush=True)
    if only:
        return
    json.dump(rows, open(O / "ladder.json", "w"), indent=1, default=str)
    summary(rows)


def nulls():
    """Post-hoc null arms in A2 space (projected GT), SET: freeze (every body held at t_e) and slow (source played at half
    speed from t_e). A path predictor must beat these 'less motion' priors before its score means anything."""
    out = {}
    for i, e in r60.manifest().items():
        if e["edit_kind"] != "SET":
            continue
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        Ps, w2c, f, W, H = gt3d(Path("scenes") / e["scene"] / "cases" / e["source_case_id"])
        Pe, w2e, _, _, _ = gt3d(Path("scenes") / e["scene"] / "cases" / e["case_id"])
        T = min(96, *(len(v["p"]) for v in Ps.values()))
        src = {b: project(v["p"][:T], w2c[:T], f, W, H)[0] for b, v in Ps.items()}
        lab = {b: project(v["p"][:T], w2e[:T], f, W, H)[0] for b, v in Pe.items() if b in src}
        fz = {b: np.repeat(u[t_e:t_e + 1], T, 0) for b, u in src.items()}
        idx = np.clip(np.round(t_e + 0.5 * (np.arange(T) - t_e)).astype(int), 0, T - 1)
        sl = {b: np.where(np.arange(T)[:, None] < t_e, u, u[idx]) for b, u in src.items()}
        out[i] = {"freeze": tpes(fz, src, lab, t_e, T), "slow": tpes(sl, src, lab, t_e, T)}
    json.dump(out, open(O / "nulls.json", "w"), indent=1)
    for k in ("freeze", "slow"):
        v = [r[k] for r in out.values() if r[k] is not None]
        print(k, len(v), round(float(np.mean(v)), 3), flush=True)


def boot(x, rng):
    x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"n": len(x), "mean": round(float(x.mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}


def summary(rows=None):
    rows = rows or json.load(open(O / "ladder.json"))
    rng = np.random.default_rng(55)
    dev = [("ball_box_rebound", "soft_push"), ("dining", "heavy_cup"), ("air_hockey", "grippy"), ("air_hockey", "soft_push"),
           ("bowling", "light_ball"), ("table_marble", "soft_push"), ("toy_car", "soft_push"), ("dining", "soft_push")]
    isdev = lambda i: any(s in i.split("__")[0] and c in i for s, c in dev)  # noqa: E731
    res = {"errors": sorted(i for i, r in rows.items() if "error" in r)}
    arms = ("A0", "A1", "A2", "A3")
    for kind in ("SET", "DELETE"):
        for sub, sel in (("all", lambda i, r: True), ("heldout", lambda i, r: not isdev(i)),
                         ("planar", lambda i, r: not r.get("vertical")), ("vertical", lambda i, r: bool(r.get("vertical")))):
            ids = [i for i, r in rows.items() if r.get("kind") == kind and sel(i, r) and all(r.get(a) is not None for a in arms)]
            if not ids:
                continue
            key = f"{kind}_{sub}"
            res[key] = {a: round(float(np.mean([rows[i][a] for i in ids])), 3) for a in arms}
            res[key]["n"] = len(ids)
            for a, b in (("A1", "A0"), ("A2", "A1"), ("A3", "A2"), ("A3", "A0")):
                res[f"{key}_{a}-{b}"] = boot([rows[i][a] - rows[i][b] for i in ids], rng)
    # round 61b: residual (delta) arms, SET only
    dar = ("A0", "A0d", "A1d", "A2", "A2d", "A3d")
    for sub, sel in (("all", lambda i, r: True), ("heldout", lambda i, r: not isdev(i)),
                     ("planar", lambda i, r: not r.get("vertical")), ("vertical", lambda i, r: bool(r.get("vertical")))):
        ids = [i for i, r in rows.items() if r.get("kind") == "SET" and sel(i, r) and all(r.get(a) is not None for a in dar)]
        if not ids:
            continue
        key = f"61b_SET_{sub}"
        res[key] = {a: round(float(np.mean([rows[i][a] for i in ids])), 3) for a in dar}
        res[key]["n"] = len(ids)
        for a, b in (("A2d", "A2"), ("A0d", "A0"), ("A1d", "A0d"), ("A2d", "A1d"), ("A3d", "A2d")):
            res[f"{key}_{a}-{b}"] = boot([rows[i][a] - rows[i][b] for i in ids], rng)
    # post-hoc: simulator fidelity. Replay = the same simulation with factor 1 (no edit); it should reproduce the source.
    rp = [r for r in rows.values() if r.get("kind") == "SET" and r.get("replay_err_px") is not None and r.get("edit_px")]
    if rp:
        ratio = np.array([r["replay_err_px"] / max(r["edit_px"], 1e-6) for r in rp])
        res["SET_replay"] = {"n": len(rp), "A2_replay_mean": round(float(np.mean([r["A2_replay"] for r in rp if r.get("A2_replay") is not None])), 3),
                             "replay_err_px_median": float(np.median([r["replay_err_px"] for r in rp])),
                             "edit_px_median": float(np.median([r["edit_px"] for r in rp])),
                             "ratio_median": round(float(np.median(ratio)), 2), "ratio_ge_0.5": int((ratio >= 0.5).sum()),
                             "A2_le_replay": int(sum(1 for r in rp if r.get("A2") is not None and r.get("A2_replay") is not None and r["A2"] <= r["A2_replay"]))}
        good = [r for r, q in zip(rp, ratio) if q < 0.25]
        res["SET_faithful_sim"] = {"n": len(good), "A2": round(float(np.mean([r["A2"] for r in good])), 3) if good else None,
                                   "A3": round(float(np.mean([r["A3"] for r in good if r.get("A3") is not None])), 3) if good else None}
    sc = {}
    for i, r in rows.items():
        if r.get("kind") == "SET" and r.get("A3") is not None:
            sc.setdefault(r["scene"], []).append((r["A2"], r["A3"], bool(r.get("vertical"))))
    res["SET_by_scene"] = {s: {"n": len(v), "A2": round(float(np.mean([x[0] for x in v])), 2),
                               "A3": round(float(np.mean([x[1] for x in v])), 2), "vertical": sum(x[2] for x in v)}
                           for s, v in sorted(sc.items())}
    for k, v in res.items():
        print(k, v, flush=True)
    json.dump(res, open(O / "s61.json", "w"), indent=1)


if __name__ == "__main__":
    {"check": check, "ladder": ladder, "summary": summary, "nulls": nulls}[sys.argv[1]]()
