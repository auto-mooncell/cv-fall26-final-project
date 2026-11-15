"""Explicit image-plane physics baseline for counterfactual tracks (no learning, no 3D).

Source-anchored: every object follows its filmed source track ("anchored") until the counterfactual makes it
diverge; only then is it simulated ("free"). Objects are discs with the pixel radius of their median mask
and equal mass (mass is not observable; r^2 made small radius errors flip outcomes). Rules, per substep:
  - anchored: position/velocity from the (smoothed, interpolated) source track;
  - free: constant-decay motion, v <- v * d per frame, d = median speed ratio of the source tracks;
  - contact between two discs where at least one is free (the inserted object starts free and at rest):
    restitution-e impulse along the normal, overlap pushed apart, both become free;
  - a source contact event (sudden velocity change of an anchored object next to another object) whose
    partner is now free is not replayed: the anchored object becomes free with its pre-event velocity;
  - walls: a source velocity jump with no object nearby is a wall/cushion contact; it defines a half-plane
    (contact centre, normal = direction of the velocity change) that free objects bounce off, with the
    restitution measured there.
  - static scene (round 18, optional `scene` from src/scene_geometry.py, a label map of the clip): a free object
    bounces off obstacle regions once its centre is within 0.8 r of them (normal from the signed distance field,
    restitution of the source walls or 0.5), starts falling (image-plane gravity 0.5 r / frame^2, no friction) when its
    ground point (centre + (0, 0.6 r)) enters a drop region after having been on the support, and on a secondary support (ramp, glass) picks up that
    region's mean residual acceleration measured on the source tracks (a slope pulls it back).
Limits by construction: perspective is ignored (pixels, not metres), walls are infinite lines, no spin.
`predict(inputs, t_e, T)` takes `tracks.load_case(...)["inputs"]` and returns {key: (T, 2)}.
"""
from __future__ import annotations

import cv2
import numpy as np

from tracks import INS, fill

_DBG = __import__("os").environ.get("PHYS_DEBUG") == "1"
DIRCHECK = __import__("os").environ.get("PHYS_DIRCHECK") == "1"  # round 87
ACC = __import__("os").environ.get("PHYS_ACC") == "1"  # round 88: free bodies keep their measured source acceleration
ACC2 = __import__("os").environ.get("PHYS_ACC2") == "1"  # round 88 amendment: without the braking component
MOMENTUM = __import__("os").environ.get("PHYS_MOMENTUM") in ("1", "2")  # round 89: partner must exchange momentum
MOM2 = __import__("os").environ.get("PHYS_MOMENTUM") == "2"  # round 89 amendment
FRAME = __import__("os").environ.get("PHYS_FRAME", "")  # round 88: "WxH": free bodies stop at the frame edge


def measured_acc(raw: np.ndarray, events_t: list, thresh: float = 1.5) -> np.ndarray:
    """round 88: a body's own acceleration while it moves freely in the source (median second difference over frames
    with speed > 1 px/frame, away (+-3 frames) from its contacts and from any velocity jump); |a| < 0.15 px/frame^2 -> 0.
    A dropped ball measures image-plane gravity; a rolling ball measures ~0 (its braking is the decay)."""
    v = np.gradient(smooth(raw), axis=0)
    a = np.gradient(v, axis=0)
    sp = np.linalg.norm(v, axis=1)
    dv = np.linalg.norm(np.diff(v, axis=0), axis=1)
    bad = np.zeros(len(raw), bool)
    for t in list(events_t) + [int(x) for x in np.nonzero(dv > thresh)[0]]:
        bad[max(t - 3, 0):t + 4] = True
    ok = (sp > 1.0) & ~bad
    if ok.sum() < 4:
        return np.zeros(2)
    if ACC2:  # round 88 amendment: braking (the component against the velocity) is the decay already; keep the rest
        vh = v / np.maximum(sp[:, None], 1e-6)
        par = np.sum(a * vh, axis=1, keepdims=True)
        a = a - np.minimum(par, 0.0) * vh
    m = np.median(a[ok], axis=0)
    return m if np.linalg.norm(m) >= 0.15 else np.zeros(2)


def smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    pad = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    return np.stack([np.convolve(pad[:, j], ker, mode="valid") for j in range(x.shape[1])], 1)


def decay_rate(tracks: dict) -> float:
    ratios = []
    for uv in tracks.values():
        s = np.linalg.norm(np.diff(smooth(uv), axis=0), axis=1)
        good = (s[:-1] > 1.0) & (s[1:] > 1.0)
        r = s[1:][good] / s[:-1][good]
        ratios += list(r[(r > 0.8) & (r < 1.05)])
    return float(np.clip(np.median(ratios), 0.9, 1.0)) if ratios else 0.99


def source_events(tracks: dict, radii: dict, thresh: float = 1.5, walls: list | None = None) -> dict:
    """{name: [(frame, partner)]}: frames where an object's velocity jumps while another object is in contact.
    Jumps with no object nearby are appended to `walls` as (point, unit normal, restitution)."""
    ev = {n: [] for n in tracks}
    vel = {n: np.gradient(smooth(uv), axis=0) for n, uv in tracks.items()}
    for n, v in vel.items():
        dv = np.linalg.norm(np.diff(v, axis=0), axis=1)
        for t in np.nonzero(dv > thresh)[0]:
            best, bd = None, 1e9
            for m, uv in tracks.items():
                if m == n:
                    continue
                d = np.linalg.norm(tracks[n][t] - uv[t]) - radii[n] - radii[m]
                if d < bd:
                    best, bd = m, d
            near = best is not None and bd < 0.6 * (radii[n] + radii[best])
            rejected = False  # round 89 fix: only a jump whose in-reach partner was rejected becomes a wall
            if MOMENTUM:
                # round 89: the partner is the nearest object within reach whose own velocity also jumps within +-3
                # frames (momentum is exchanged); a jump with no such partner is a wall / static obstacle
                cands = sorted((float(np.linalg.norm(tracks[n][t] - uv[t]) - radii[n] - radii[m]), m)
                               for m, uv in tracks.items() if m != n)
                best0, bd0 = best, bd
                best, near = None, False
                for d_m, m in cands:
                    if d_m >= 0.6 * (radii[n] + radii[m]):
                        break
                    vm = vel[m]
                    dvm = np.linalg.norm(np.diff(vm[max(t - 3, 0):min(t + 5, len(vm))], axis=0), axis=1)
                    if len(dvm) and dvm.max() > thresh:
                        best, bd, near = m, d_m, True
                        break
                if not near and MOM2 and best0 is not None and bd0 < 0.6 * (radii[n] + radii[best0]):
                    # round 89 amendment: no partner exchanged momentum (a chain's middle body can pass a push on while
                    # barely moving): keep the nearest one if the impulse direction is possible, else it is a wall
                    vb_, va_ = v[max(t - 2, 0)], v[min(t + 3, len(v) - 1)]
                    u, jmp = tracks[n][t] - tracks[best0][t], va_ - vb_
                    if np.linalg.norm(u) > 1e-6 and np.linalg.norm(jmp) > 1e-6 and                             float(np.dot(jmp / np.linalg.norm(jmp), u / np.linalg.norm(u))) > 0.2:
                        best, bd, near = best0, bd0, True
                rejected = (not near) and best0 is not None and bd0 < 0.6 * (radii[n] + radii[best0])
                if not near:
                    best, bd = best0, bd0
            if near and DIRCHECK:
                # round 87: a contact must push n away from its partner (the velocity change has a positive component
                # along partner -> n); otherwise the jump is a wall / static obstacle (a crib seen next to a ball that
                # is nearer the camera is not a contact with that ball)
                vb_, va_ = v[max(t - 2, 0)], v[min(t + 3, len(v) - 1)]
                u = tracks[n][t] - tracks[best][t]
                jmp = va_ - vb_
                if np.linalg.norm(u) > 1e-6 and np.linalg.norm(jmp) > 1e-6:
                    near = float(np.dot(jmp / np.linalg.norm(jmp), u / np.linalg.norm(u))) > 0.2
            if near:
                if not ev[n] or t - ev[n][-1][0] > 3:
                    ev[n].append((int(t), best))
            elif walls is not None and (best is None or DIRCHECK or rejected or bd > 2.0 * (radii[n] + radii[best])):
                vb, va = v[max(t - 2, 0)], v[min(t + 3, len(v) - 1)]
                jump = va - vb
                if np.linalg.norm(jump) < 1e-6 or np.linalg.norm(vb) < 1.0:
                    continue
                nrm = jump / np.linalg.norm(jump)
                vin = float(np.dot(vb, nrm))
                if vin >= 0:  # not moving into the wall
                    continue
                if vin > -1.0 or float(np.dot(va, nrm)) < 0.3 * -vin:  # need a clear reversal, not a stop
                    continue
                rest = float(np.clip(np.dot(va, nrm) / -vin, 0.2, 1.0))
                p = tracks[n][t]
                if not any(np.linalg.norm(p - q) < 2 * radii[n] and np.dot(nrm, m_) > 0.9 for q, m_, _ in walls):
                    walls.append((p.copy(), nrm, rest))
    return ev


def restitution(tracks: dict, events: dict, default: float = 0.9) -> float:
    """Median restitution of the object-object contacts seen in the source (relative normal velocity
    after / before), i.e. the scene's material behaviour identified from the input video."""
    vel = {n: np.gradient(smooth(uv), axis=0) for n, uv in tracks.items()}
    es = []
    for n, evs in events.items():
        for t, m in evs:
            T = len(tracks[n])
            b, a = max(t - 3, 0), min(t + 3, T - 1)
            nrm = tracks[m][t] - tracks[n][t]
            if np.linalg.norm(nrm) < 1e-6:
                continue
            nrm = nrm / np.linalg.norm(nrm)
            before = float(np.dot(vel[m][b] - vel[n][b], nrm))
            after = float(np.dot(vel[m][a] - vel[n][a], nrm))
            if before < -0.5:
                es.append(np.clip(-after / before, 0.0, 1.0))
    return float(np.median(es)) if es else default


def _scene_setup(scene: dict, src: dict, vsrc: dict, radii: dict, d: float, walls: list, seen: dict | None = None) -> dict:
    lab = scene["lab"]
    obst = (lab == 2).astype(np.uint8)
    sdf = cv2.distanceTransform(1 - obst, cv2.DIST_L2, 5) - cv2.distanceTransform(obst, cv2.DIST_L2, 5)
    gy, gx = np.gradient(cv2.GaussianBlur(sdf.astype(np.float32), (0, 0), 3))
    acc = []
    for cm in scene.get("comps", []):  # residual acceleration (beyond the rolling decay) on each secondary support
        a_l = []
        for k, uv in src.items():
            g = uv + np.array([0.0, 0.6 * radii.get(k, 10.0)])
            a = np.gradient(vsrc[k], axis=0)
            ok = np.ones(len(uv), bool) if seen is None else seen[k]
            for t_ in range(3, len(uv) - 3):
                if not ok[t_ - 3:t_ + 4].all():  # observed frames only: a held (filled) track end is not a stop
                    continue
                x, y = int(g[t_, 0]), int(g[t_, 1])
                if 0 <= x < lab.shape[1] and 0 <= y < lab.shape[0] and cm[y, x] and np.linalg.norm(vsrc[k][t_]) > 0.5:
                    a_l.append(a[t_] - (d - 1) * vsrc[k][t_])
        acc.append(np.median(a_l, 0) if len(a_l) >= 6 else np.zeros(2))
    e_obs = float(np.median([w[2] for w in walls])) if walls else 0.5
    return {"lab": lab, "sdf": sdf, "gx": gx, "gy": gy, "comps": scene.get("comps", []), "acc": acc, "e": e_obs,
            "falling": set(), "on_support": set(), "ignore": {}}


def _scene_step(sc: dict, n: str, pos: dict, vel: dict, r: float, substeps: int) -> None:
    lab = sc["lab"]
    g = pos[n] + np.array([0.0, 0.6 * r])
    x, y = int(round(g[0])), int(round(g[1]))
    if not (0 <= x < lab.shape[1] and 0 <= y < lab.shape[0]):
        return
    L = lab[y, x]
    if L == 1:
        sc["on_support"].add(n)
    if L == 3 and n in sc["on_support"]:
        sc["falling"].add(n)
        return
    # obstacle contact on the disc, not the ground point: the ball's outline reaches a box face / cushion / back wall
    # when its centre is 0.8 r from the obstacle mask (a ground-point test let balls overlap far walls by ~1.6 r)
    xc, yc = int(round(pos[n][0])), int(round(pos[n][1]))
    if not (0 <= xc < lab.shape[1] and 0 <= yc < lab.shape[0]):
        xc, yc = x, y
    s = float(sc["sdf"][yc, xc]) - 0.8 * r
    if n not in sc["ignore"]:  # centre inside an obstacle when it became free (mask noise): ignore it until out;
        sc["ignore"][n] = float(sc["sdf"][yc, xc]) < -0.3 * r  # merely touching one (ball against a wall) is a contact
    if sc["ignore"][n]:
        sc["ignore"][n] = float(sc["sdf"][yc, xc]) < 0
    elif s < 0:
        nv = np.array([sc["gx"][yc, xc], sc["gy"][yc, xc]], np.float64)
        if np.linalg.norm(nv) > 1e-6:
            nv = nv / np.linalg.norm(nv)
            pos[n] = pos[n] + nv * (0.5 - s)
            vn = float(np.dot(vel[n], nv))
            if vn < 0:
                vel[n] = vel[n] - (1 + sc["e"]) * vn * nv
    for cm, ac in zip(sc["comps"], sc["acc"]):
        if cm[y, x]:
            vel[n] = vel[n] + ac / substeps


def horizon_from_tracks(raw: dict, H: int) -> float | None:
    """Round 19: horizon row y_h of the support plane from apparent size: for a ball of fixed size on a plane viewed by
    a pinhole camera with a level horizon, radius r = a (y - y_h). Per track with real depth motion (y range > 2 r,
    correlation > 0.7) fit r against y; y_h = median over such tracks. None if no track moves in depth."""
    from tracks import _radius
    ys = []
    for d in raw.values():
        ok = np.nonzero(d["area"] > 0)[0]
        if len(ok) < 8:
            continue
        y = d["uv"][ok, 1].astype(np.float64)
        r = np.sqrt(d["area"][ok] / np.pi)
        if np.ptp(y) < 2 * _radius(d["area"]) or np.corrcoef(y, r)[0, 1] < 0.7:
            continue
        a, b = np.polyfit(y, r, 1)
        if a <= 0:
            continue
        yh = -b / a
        if -2 * H < yh < y.min() - 1.5 * float(np.median(r)):
            ys.append(yh)
    return float(np.median(ys)) if ys else None


class Persp:
    """Image <-> rectified ground raster for a level camera with horizon y_h, principal x cx and focal f (px):
    ground (X, D) ~ ((x - cx) / (y - y_h), f / (y - y_h)), scaled by S = y_ref - y_h so that one raster pixel equals one
    image pixel at row y_ref, and shifted into a raster of at most 4096 x 4096."""

    def __init__(self, y_h: float, W: int, H: int, y_ref: float, f: float | None = None):
        self.y_h, self.cx, self.f = y_h, W / 2.0, f or float(W)
        self.S = max(y_ref - y_h, 1.0)
        self.y_min = max(y_h + 0.04 * H, y_h + self.S * self.f / 4000.0)  # rows above this are not mapped (far field)
        ys = np.array([self.y_min, H], np.float64)
        D = self.S * self.f / (ys - y_h)
        X = self.S * (np.array([0.0, W]) - self.cx)[:, None] / (ys - y_h)[None]
        self.x0, self.d0 = -X.min(), -D.min()
        self.Wr = int(min(4096, np.ceil(X.max() - X.min()) + 2))
        self.Hr = int(min(4096, np.ceil(D.max() - D.min()) + 2))
        S, x0, d0 = self.S, self.x0, self.d0
        self.M = np.array([[S, x0, -S * self.cx - x0 * y_h], [0, d0, S * self.f - d0 * y_h], [0, 1, -y_h]], np.float64)

    def fwd(self, p):
        p = np.asarray(p, np.float64)
        y = np.maximum(p[..., 1], self.y_min)
        X = self.S * (p[..., 0] - self.cx) / (y - self.y_h) + self.x0
        D = self.S * self.f / (y - self.y_h) + self.d0
        return np.stack([X, D], -1)

    def inv(self, q):
        q = np.asarray(q, np.float64)
        y = self.S * self.f / np.maximum(q[..., 1] - self.d0, 1e-6) + self.y_h
        x = (q[..., 0] - self.x0) * (y - self.y_h) / self.S + self.cx
        return np.stack([x, y], -1)

    def scale(self, y):
        """ground raster px per image px at row y"""
        return self.S / (np.maximum(np.asarray(y, np.float64), self.y_min) - self.y_h)

    def warp(self, img):
        import cv2
        return cv2.warpPerspective(img, self.M, (self.Wr, self.Hr), flags=cv2.INTER_NEAREST, borderValue=0)


def predict_persp(inputs: dict, t_e: int, T: int, persp: "Persp", scene: dict | None = None, **kw) -> dict:
    """Round 19: the same physics on the rectified ground plane (perspective-correct speeds, distances and contact
    sizes); outputs mapped back to the image. Falling off an edge is not modelled here (drop regions are ignored)."""
    gi = {}
    for k, v in inputs.items():
        g = dict(v)
        if "uv" in v:
            uv = np.asarray(v["uv"], np.float64)
            g["uv"] = np.where(np.isnan(uv), np.nan, persp.fwd(np.nan_to_num(uv))).astype(np.float32)
            if "r" in v:
                ok = ~np.isnan(uv[:, 1])
                ym = float(np.median(uv[ok, 1])) if ok.any() else persp.y_min + 1
                g["r"] = float(v["r"] * persp.scale(ym))
        if k == INS:
            c = np.asarray(v["c"], np.float64)
            g["c"] = persp.fwd(c).astype(np.float32)
            g["r"] = float(v["r"] * persp.scale(c[1]))
            if v.get("discs"):
                g["discs"] = [tuple(persp.fwd(np.array([x, y]))) + (float(r * persp.scale(y)),) for x, y, r in v["discs"]]
        gi[k] = g
    sc = None
    if scene is not None:
        lab = persp.warp(scene["lab"].astype(np.uint8))
        lab[lab == 3] = 0  # no falling on the ground plane
        sc = {"lab": lab, "comps": [persp.warp(c.astype(np.uint8)).astype(bool) for c in scene.get("comps", [])]}
    out = predict(gi, t_e, T, scene=sc, **kw)
    return {k: np.where(np.isnan(v), np.nan, persp.inv(np.nan_to_num(v))).astype(np.float32) for k, v in out.items()}


def predict(inputs: dict, t_e: int, T: int, e_rest: float | None = None, substeps: int = 8, scene: dict | None = None) -> dict:
    raw = {k: fill(v["uv"][:T]) for k, v in inputs.items() if k != INS}
    src = {k: smooth(uv) for k, uv in raw.items()}  # for velocities and event detection
    radii = {k: max(v["r"], 2.0) for k, v in inputs.items() if "r" in v}  # delete/force entries carry no radius
    d = decay_rate(src)
    walls: list = []
    events = source_events(src, radii, walls=walls)
    if e_rest is None:
        e_rest = restitution(src, events)
    vsrc = {k: np.gradient(uv, axis=0) for k, uv in src.items()}
    acc = {k: measured_acc(raw[k], [t for t, _ in events.get(k, [])]) for k in src} if ACC else {}
    fw, fh = (float(x) for x in FRAME.split("x")) if FRAME else (None, None)
    contacts = {k: [] for k in src}  # per object: (other, frame) of every source contact it took part in
    for a_, evs in events.items():
        for te_, b_ in evs:
            contacts[a_].append((b_, te_))
            if b_ in contacts:
                contacts[b_].append((a_, te_))
    seen = {k: ~np.isnan(np.asarray(v["uv"][:T], np.float64)[:, 0]) for k, v in inputs.items() if k != INS}
    sc = _scene_setup(scene, src, vsrc, radii, d, walls, seen) if scene is not None else None
    op = inputs[INS].get("op")  # round 3: "delete" / "force" act on an existing object, no inserted body
    ins_static = bool(inputs[INS].get("static", False))
    discs = inputs[INS].get("discs") or []
    # a static multi-disc obstacle (plank, stroke) is one static body per disc; otherwise one disc
    if op in ("delete", "force", "set"):
        ins_bodies = []
    else:
        ins_bodies = [f"{INS}#{k}" for k in range(len(discs))] if ins_static and len(discs) > 1 else [INS]
    names = list(src) + ins_bodies
    pos = {k: raw[k][t_e].copy() for k in src}
    vel = {k: vsrc[k][t_e].copy() for k in src}
    free = {k: False for k in src}
    static = {k: False for k in names}
    if not ins_bodies:
        pass
    elif ins_bodies == [INS]:
        pos[INS] = inputs[INS]["c"].astype(np.float64).copy()
    else:
        for k, (x, y, r) in zip(ins_bodies, discs):
            pos[k] = np.array([x, y], np.float64)
            radii[k] = max(float(r), 2.0)
    for k in ins_bodies:
        vel[k] = np.zeros(2)
        free[k] = True
        static[k] = ins_static
    mass = {k: 1.0 for k in names}
    # round 60: op "set" (PCVE parameter edits) -- mass / restitution / friction / initial_velocity of one target
    dk, e_obj, resim, launch, bounced = {}, {}, set(), {}, set()
    free_at = {}  # round 85: an edited body freed just before its first source bounce (restitution edits)
    tg = inputs[INS].get("target") if op == "set" else None
    for k_ in ([tg] if isinstance(tg, str) else list(tg or [])):
        if k_ not in src:
            continue
        prop, fac = inputs[INS]["prop"], float(inputs[INS]["factor"])
        if inputs[INS].get("to") is not None and prop == "restitution":  # round 85: "SET x.restitution TO v"
            fac = float(inputs[INS]["to"]) / max(float(e_rest), 0.05)
        # the body's own launch speed and free-flight decay, from the raw track up to its first velocity jump
        # (a smoothed track under-reads the launch at the clip edge; decay measured after a bounce over-brakes)
        disp = np.diff(raw[k_], axis=0)
        sp = np.linalg.norm(disp, axis=1)
        mv = np.nonzero(sp[t_e:] > 0.5)[0]
        t0 = t_e + int(mv[0]) if len(mv) else t_e
        dv = np.linalg.norm(np.diff(disp, axis=0), axis=1)
        jumps = np.nonzero(dv[t0 + 1:] > max(1.5, 0.25 * float(np.median(sp[t0:t0 + 4])) if t0 + 4 <= len(sp) else 1.5))[0]
        t1 = t0 + 1 + int(jumps[0]) if len(jumps) else len(sp)
        seg = sp[t0:t1]
        rr = seg[1:] / np.maximum(seg[:-1], 1e-6)
        rr = rr[(seg[:-1] > 2.0) & (rr > 0.8) & (rr < 1.05)]
        own = float(np.clip(np.median(rr), 0.85, 1.0)) if len(rr) >= 3 else d
        resim.add(k_)
        if prop == "mass":
            mass[k_] = fac
        elif prop == "restitution":
            e_obj[k_] = fac
            if inputs[INS].get("free_at_bounce"):  # round 85: otherwise an anchored body replays its source bounce
                free_at[k_] = max(t_e, t1 - 2)
        elif prop == "friction":
            dk[k_] = float(np.clip(1.0 - (1.0 - own) * fac, 0.3, 1.0))
        elif prop == "initial_velocity":
            dk[k_] = own
        if prop in ("initial_velocity", "friction") and len(mv) and mv[0] <= 6:  # moving from the edit frame on
            v0 = np.median(disp[t0:min(t0 + 4, max(t1, t0 + 1))], axis=0)
            launch[k_] = (t0, v0 * (fac if prop == "initial_velocity" else 1.0))
    out = {k: np.full((T, 2), np.nan, np.float32) for k in names}
    for k in src:
        out[k][:t_e] = raw[k][:t_e]
    gone = set()
    if op == "delete" and inputs[INS]["target"] in src:  # removed at t_e: its source contacts are not replayed
        gone.add(inputs[INS]["target"])
        free[inputs[INS]["target"]] = True
    elif op == "force" and inputs[INS]["target"] in src:
        k = inputs[INS]["target"]
        free[k] = True
        vel[k] = vsrc[k][t_e] + np.asarray(inputs[INS]["force"], np.float64)
    for t in range(t_e, T):
        def cut(n, te_, partner):  # the push n received from partner at te_ no longer happens
            if n in resim or partner in resim:  # round 60: contacts of an edited body are re-simulated
                return True
            if free.get(partner, False):
                return True
            # Newton's cradle: a partner that barely moved passed on a push it got itself within +-4 frames;
            # if that pusher has diverged, the chain is cut here too
            return any(c != n and abs(tc - te_) <= 4 and free.get(c, False) for c, tc in contacts[partner])

        changed = True
        while changed:  # do not replay a source contact whose partner has diverged; repeat to a fixed point so a
            changed = False  # chain passed on within one frame (grey -> brown -> orange) is cut wherever it diverged
            for n in src:
                if not free[n]:
                    for (te_, partner) in events[n]:
                        if t <= te_ <= t + 1 and cut(n, te_, partner):
                            if _DBG:
                                print("free (event not replayed)", t, n, "partner", partner, flush=True)
                            free[n] = True
                            # pre-event velocity: median of frames te-8..te-3 (the 5-frame smoothing already carries
                            # part of the impact at te-2; a duck at rest would slide off with the hit it never got)
                            vel[n] = np.median(vsrc[n][max(te_ - 8, 0):max(te_ - 2, 1)], axis=0).copy()
                            changed = True
                            break
        for k_, tf in list(free_at.items()):  # round 85
            if t == tf and not free[k_]:
                free[k_] = True
                pos[k_] = raw[k_][t].copy()
                vel[k_] = vsrc[k_][t].copy()
                free_at.pop(k_)
        for k_, (tl, vl) in list(launch.items()):  # round 60: the edited body is launched free
            if t == tl:
                free[k_] = True
                pos[k_] = raw[k_][t].copy()
                vel[k_] = np.asarray(vl, np.float64).copy()
                launch.pop(k_)
        for n in names:  # record the state at frame t, then integrate to t + 1
            if n in gone:
                continue
            if n in src and not free[n]:
                pos[n] = raw[n][t].copy()
            out[n][t] = pos[n]
        for s in range(1, substeps + 1):
            tau = t + s / substeps
            for n in names:
                if n in gone:
                    continue
                if n in src and not free[n]:
                    i0 = min(int(tau), T - 1)
                    i1 = min(i0 + 1, T - 1)
                    a = tau - i0
                    pos[n] = (1 - a) * raw[n][i0] + a * raw[n][i1]
                    vel[n] = vsrc[n][i0]
                elif not static[n]:
                    pos[n] = pos[n] + vel[n] / substeps
                    if sc is not None and n in sc["falling"]:
                        vel[n] = vel[n] + np.array([0.0, 0.5 * radii.get(n, 10.0) / substeps])
                        continue
                    vel[n] = vel[n] * (dk.get(n, d) if n not in bounced else d) ** (1 / substeps)
                    if ACC and n in acc:
                        vel[n] = vel[n] + acc[n] / substeps
                    if fw is not None and not (0 <= pos[n][0] <= fw and 0 <= pos[n][1] <= fh):
                        pos[n] = np.clip(pos[n], [0, 0], [fw, fh])
                        vel[n] = np.zeros(2)
                    for p_w, n_w, e_w in walls:  # bounce off cushions seen in the source
                        depth = float(np.dot(pos[n] - p_w, n_w))
                        if depth < 0 and float(np.dot(vel[n], n_w)) < 0:
                            pos[n] = pos[n] - depth * n_w
                            e_n = float(np.clip(e_w * e_obj.get(n, 1.0), 0.0, 1.0))
                            bounced.add(n)  # round 60: after a bounce the body brakes like the scene, not its launch
                            vel[n] = vel[n] - (1 + e_n) * float(np.dot(vel[n], n_w)) * n_w
                    if sc is not None:
                        _scene_step(sc, n, pos, vel, radii.get(n, 10.0), substeps)
            for i, a_ in enumerate(names):
                for b_ in names[i + 1:]:
                    if a_ in gone or b_ in gone or not (free[a_] or free[b_]):
                        continue
                    dv = pos[b_] - pos[a_]
                    dist = float(np.linalg.norm(dv))
                    rr = radii[a_] + radii[b_]
                    if dist >= rr or dist < 1e-6:
                        continue
                    nrm = dv / dist
                    rel = float(np.dot(vel[b_] - vel[a_], nrm))
                    ma = np.inf if static[a_] else mass[a_]
                    mb = np.inf if static[b_] else mass[b_]
                    inv = (0 if np.isinf(ma) else 1 / ma) + (0 if np.isinf(mb) else 1 / mb)
                    if rel < 0 and inv > 0:
                        e_ab = float(np.clip(e_rest * e_obj.get(a_, 1.0) * e_obj.get(b_, 1.0), 0.0, 1.0))
                        bounced.update((a_, b_))
                        j = -(1 + e_ab) * rel / inv
                        if not np.isinf(ma):
                            vel[a_] = vel[a_] - j / ma * nrm
                        if not np.isinf(mb):
                            vel[b_] = vel[b_] + j / mb * nrm
                    over = rr - dist
                    if not static[a_]:
                        pos[a_] = pos[a_] - nrm * over * (0.5 if not static[b_] else 1.0)
                    if not static[b_]:
                        pos[b_] = pos[b_] + nrm * over * (0.5 if not static[a_] else 1.0)
                    for n in (a_, b_):
                        if n not in ins_bodies and not free[n]:
                            if _DBG:
                                print("free (contact)", t, n, "with", a_ if n == b_ else b_, round(dist, 1), round(rr, 1), flush=True)
                            free[n] = True
    if not ins_bodies:
        out[INS] = np.full((T, 2), np.nan, np.float32)
    elif ins_bodies != [INS]:
        for k in ins_bodies:
            out.pop(k)
        out[INS] = np.repeat(np.asarray(inputs[INS]["c"], np.float32)[None], T, 0)
    return out
