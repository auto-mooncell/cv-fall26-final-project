"""Trajectory-only counterfactual pairs for the track predictor (PyBullet, no rendering, CPU).

Each sample: a planar scene filmed by a random oblique camera; source rollout and the same initial state with
an intervention inserted at t_e. Stored per object: the projected 2D centre track (1280x720 pixel frame,
24 fps, 96 frames, NaN when out of view) for both rollouts and its pixel radius; the intervention as a set of
discs (x, y, r in pixels at t_e) with a static flag, plus its own target track. Randomised per scene: camera,
object kinds (sphere / disc like curling stones and mallets / cube), sizes, counts, sliding and rolling
friction, restitution (0.05-0.95, shared material), cushions (walls on a random rectangle, half the scenes),
intervention kind (ball, disc, box dynamic; block, post, plank, stroke static -- block/post are immovable
single obstacles, added for D4; stroke is held out by default) and t_e.
About 20% of samples are kept even if the intervention has no effect, so the model learns to change nothing.
Shards of --per-shard samples in one compressed npz each (few files). Each sample also stores its true
physical parameters (`params`, see PARAM_NAMES; `obj_mass`) for the oracle-parameter diagnostic only; they are
derived from values already drawn, so adding them does not change the random stream or the samples.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pybullet as p

FPS, SUB, T = 24, 10, 96
W, H = 1280, 720
NMAX, MMAX = 6, 8
PARAM_NAMES = ["rest", "fric", "roll_x100", "damp", "wall_rest", "has_walls", "wall_x0", "wall_x1", "wall_y0", "wall_y1",
               "cam_sin_yaw", "cam_cos_yaw", "cam_pitch_div90", "cam_dist_div4", "cam_fov_div60",
               "obj_sphere", "obj_disc", "obj_cube", "ins_ball", "ins_disc", "ins_box", "ins_plank", "ins_stroke",
               "ins_mass", "size_x10"]


def param_vector(scene, cam, ins, kind):
    m = scene["mat"]
    w = scene.get("walls") or [0.0, 0.0, 0.0, 0.0]
    return np.array([m["rest"], m["fric"], m["roll"] * 100, m["damp"], m["wall_rest"], float("walls" in scene), *w,
                     math.sin(math.radians(cam["yaw"])), math.cos(math.radians(cam["yaw"])), cam["pitch"] / 90,
                     cam["dist"] / 4, cam["fov"] / 60,
                     *[float(scene["kind"] == k) for k in ("sphere", "disc", "cube")],
                     *[float(kind == k) for k in ("ball", "disc", "box", "plank", "stroke")],  # block/post: all 0
                     float(ins.get("mass", 0.0)), scene["size"] * 10], np.float32)


CAM_WIDE = False  # C-cam (round 2): pitch down to -8 deg, distance up to 6 m
SCALE_WIDE = False  # C-scale (round 2): object size up to 0.20 m


def camera(rng):
    tgt = [float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.2, 0.2)), 0.0]
    c = {"target": tgt, "dist": float(rng.uniform(1.8, 6.0 if CAM_WIDE else 4.0)), "yaw": float(rng.uniform(-180, 180)),
         "pitch": float(rng.uniform(-75, -8 if CAM_WIDE else -15)), "fov": float(rng.uniform(35, 60))}
    view = np.array(p.computeViewMatrixFromYawPitchRoll(tgt, c["dist"], c["yaw"], c["pitch"], 0, 2)).reshape(4, 4).T
    proj = np.array(p.computeProjectionMatrixFOV(c["fov"], W / H, 0.05, 30)).reshape(4, 4).T
    return c, view, proj


def project(view, proj, pts):
    """pts (..., 3) world -> (..., 2) pixels; NaN if behind the camera or outside the frame (with margin)."""
    ph = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], -1)
    clip = ph @ (proj @ view).T
    w = clip[..., 3:4]
    ndc = clip[..., :2] / np.where(np.abs(w) < 1e-9, 1e-9, w)
    uv = np.stack([(ndc[..., 0] + 1) / 2 * W, (1 - ndc[..., 1]) / 2 * H], -1)
    bad = (w[..., 0] <= 0) | (uv[..., 0] < -0.05 * W) | (uv[..., 0] > 1.05 * W) | (uv[..., 1] < -0.05 * H) | (uv[..., 1] > 1.05 * H)
    uv[bad] = np.nan
    return uv


def pixel_radius(view, proj, centre, r):
    """Apparent radius: project a point r away along the camera's right axis."""
    right = np.linalg.inv(view)[:3, 0]
    a, b = project(view, proj, np.stack([centre, centre + r * right]))
    return float(np.linalg.norm(a - b)) if not np.isnan(a).any() and not np.isnan(b).any() else float("nan")


def body(o, mat):
    k, s = o["kind"], o.get("size", 0.0)
    if k == "sphere":
        col, vis, z = p.createCollisionShape(p.GEOM_SPHERE, radius=s), -1, s
    elif k == "disc":
        h = 0.5 * s
        col, vis, z = p.createCollisionShape(p.GEOM_CYLINDER, radius=s, height=h), -1, h / 2
    elif k == "cube":
        col, vis, z = p.createCollisionShape(p.GEOM_BOX, halfExtents=[s * 0.8] * 3), -1, s * 0.8
    elif k == "plank":
        col, vis, z = p.createCollisionShape(p.GEOM_BOX, halfExtents=[o["len"] / 2, 0.025, 0.05]), -1, 0.05
    else:
        raise ValueError(k)
    mass = 0.0 if o.get("static") else o["mass"]
    b = p.createMultiBody(mass, col, vis, basePosition=[o["pos"][0], o["pos"][1], z],
                          baseOrientation=p.getQuaternionFromEuler([0, 0, o.get("yaw", 0.0)]))
    p.changeDynamics(b, -1, restitution=mat["rest"], lateralFriction=mat["fric"], rollingFriction=mat["roll"],
                     spinningFriction=0.001, linearDamping=mat["damp"], angularDamping=0.05)
    return b


def build(scene):
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1 / (FPS * SUB))
    plane = p.createMultiBody(0, p.createCollisionShape(p.GEOM_PLANE), -1)
    mat = scene["mat"]
    p.changeDynamics(plane, -1, restitution=mat["rest"], lateralFriction=mat["fric"], rollingFriction=mat["roll"])
    if scene.get("walls"):
        x0, x1, y0, y1 = scene["walls"]
        for cx, cy, hx, hy in (((x0 + x1) / 2, y0, (x1 - x0) / 2, 0.03), ((x0 + x1) / 2, y1, (x1 - x0) / 2, 0.03),
                               (x0, (y0 + y1) / 2, 0.03, (y1 - y0) / 2), (x1, (y0 + y1) / 2, 0.03, (y1 - y0) / 2)):
            w = p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, 0.05]), -1, basePosition=[cx, cy, 0.05])
            p.changeDynamics(w, -1, restitution=mat["wall_rest"], lateralFriction=0.3)
    ids = [body(o, mat) for o in scene["objects"]]
    for b, o in zip(ids, scene["objects"]):
        p.resetBaseVelocity(b, o["vel"] + [0.0], [0, 0, 0])
    return ids


def insert_bodies(ins, mat):
    if ins["kind"] in ("ball", "disc", "box", "block", "post"):
        kind = {"ball": "sphere", "disc": "disc", "box": "cube", "block": "cube", "post": "disc"}[ins["kind"]]
        return [body({**ins, "kind": kind, "static": ins["kind"] in ("block", "post")}, mat)]
    out = []
    for (x0, y0), (x1, y1) in zip(ins["points"][:-1], ins["points"][1:]):
        out.append(body({"kind": "plank", "len": math.hypot(x1 - x0, y1 - y0), "pos": [(x0 + x1) / 2, (y0 + y1) / 2],
                         "yaw": math.atan2(y1 - y0, x1 - x0), "static": True}, mat))
    return out


def apply_op(ins, ids):
    """Round 3 operations on existing bodies at t_e: delete removes the body, force sets a new velocity.
    Returns the index of a removed body (or None)."""
    if ins["kind"] == "delete":
        p.removeBody(ids[ins["target"]])
        return ins["target"]
    if ins["kind"] == "force":
        _, ang = p.getBaseVelocity(ids[ins["target"]])
        p.resetBaseVelocity(ids[ins["target"]], ins["vel"] + [0.0], ang)
    return None


LAST_OVERLAP = False  # set by rollout: did an inserted body overlap (or touch) a scene object when it appeared?
LAST_CONTACT = None  # set by rollout: (T, n) bool, scene object i touches an inserted body during the substeps after frame t
LAST_PAIR = None  # set by rollout: (T, n, n) bool, scene objects i and j touch during the substeps after frame t (symmetric)
OVERLAP_MARGIN = 0.002  # m


def rollout(scene, ins=None, t_e=0):
    global LAST_OVERLAP, LAST_CONTACT, LAST_PAIR
    LAST_OVERLAP = False
    ids = build(scene)
    LAST_CONTACT = np.zeros((T, len(ids)), bool)
    LAST_PAIR = np.zeros((T, len(ids), len(ids)), bool)
    traj = np.zeros((T, len(ids), 3))
    ins_ids, ins_traj = [], np.full((T, 3), np.nan)
    removed = None
    for t in range(T):
        if ins is not None and t == t_e:
            if ins["kind"] in ("delete", "force"):
                removed = apply_op(ins, ids)
            else:
                ins_ids = insert_bodies(ins, scene["mat"])
                p.performCollisionDetection()
                LAST_OVERLAP = any(p.getClosestPoints(a, b, OVERLAP_MARGIN) for a in ins_ids for b in ids)
        traj[t] = [p.getBasePositionAndOrientation(b)[0] if i != removed else (np.nan, np.nan, np.nan) for i, b in enumerate(ids)]
        if ins_ids:
            ins_traj[t] = np.mean([p.getBasePositionAndOrientation(b)[0] for b in ins_ids], 0)
        for _ in range(SUB):
            p.stepSimulation()
            if ins_ids:  # round 4: true 3D contact labels with the intervention (no RNG use: samples unchanged)
                for i, b in enumerate(ids):
                    if i != removed and not LAST_CONTACT[t, i] and any(p.getContactPoints(a, b) for a in ins_ids):
                        LAST_CONTACT[t, i] = True
            for i in range(len(ids)):  # round 9: object-object contacts (interaction graph labels), source and target
                for j in range(i + 1, len(ids)):
                    if removed not in (i, j) and not LAST_PAIR[t, i, j] and p.getContactPoints(ids[i], ids[j]):
                        LAST_PAIR[t, i, j] = LAST_PAIR[t, j, i] = True
    return traj, ins_traj


def scene_spec(rng):
    kind = str(rng.choice(["sphere", "disc", "cube"], p=[0.5, 0.35, 0.15]))
    size = float(rng.uniform(0.03, 0.20 if SCALE_WIDE else 0.12))
    mat = {"rest": float(rng.uniform(0.05, 0.95)), "fric": float(rng.uniform(0.05, 0.6)),
           "roll": float(rng.uniform(0.0, 0.01)), "damp": float(rng.uniform(0.0, 0.6)), "wall_rest": float(rng.uniform(0.3, 0.9))}
    objs = []
    n_act, n_by = int(rng.integers(1, 4)), int(rng.integers(0, 4))
    for i in range(n_act + n_by):
        s = size * float(rng.uniform(0.85, 1.15))
        for _ in range(50):
            pos = [float(rng.uniform(-0.9, 0.9)), float(rng.uniform(-0.5, 0.5))]
            if all(math.hypot(pos[0] - o["pos"][0], pos[1] - o["pos"][1]) > 3 * size for o in objs):
                break
        o = {"kind": kind, "size": s, "pos": pos, "mass": float(rng.uniform(0.5, 1.5)), "vel": [0.0, 0.0], "yaw": float(rng.uniform(0, math.pi))}
        if i < n_act:  # aim at another object or the centre
            aim = np.array(objs[int(rng.integers(len(objs)))]["pos"]) if objs and rng.random() < 0.6 else rng.uniform([-0.3, -0.2], [0.3, 0.2])
            d = aim - np.array(pos)
            ang = math.atan2(d[1], d[0]) + float(rng.normal(0, 0.15))
            sp = float(rng.uniform(0.5, 2.5))
            o["vel"] = [sp * math.cos(ang), sp * math.sin(ang)]
        objs.append(o)
    scene = {"objects": objs, "mat": mat, "kind": kind, "size": size}
    if rng.random() < 0.5:
        scene["walls"] = [float(rng.uniform(-1.6, -1.0)), float(rng.uniform(1.0, 1.6)), float(rng.uniform(-1.0, -0.6)), float(rng.uniform(0.6, 1.0))]
    return scene


def sample_op(kind, rng, src_traj, scene, t_e):
    """Round 3: delete or force an existing object (prefer movers for force, any object for delete)."""
    n = len(scene["objects"])
    if kind == "delete":
        return {"kind": "delete", "target": int(rng.integers(n))}
    movers = [i for i, o in enumerate(scene["objects"]) if np.hypot(*o["vel"]) > 0]
    k = int(rng.choice(movers)) if movers and rng.random() < 0.7 else int(rng.integers(n))
    v = (src_traj[min(t_e + 1, T - 1), k, :2] - src_traj[max(t_e - 1, 0), k, :2]) * FPS / 2
    sp = float(np.hypot(*v))
    if sp > 0.2:
        ang = math.atan2(v[1], v[0]) + math.radians(float(rng.uniform(-60, 60)))
        sp = sp * float(rng.uniform(0.0, 4.0))
    else:
        ang, sp = float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(0.5, 2.5))
    return {"kind": "force", "target": k, "vel": [sp * math.cos(ang), sp * math.sin(ang)]}


def sample_insertion(kind, rng, src_traj, scene, t_e):
    if kind in ("delete", "force"):
        return sample_op(kind, rng, src_traj, scene, t_e)
    movers = [i for i, o in enumerate(scene["objects"]) if np.hypot(*o["vel"]) > 0]
    a = int(rng.choice(movers))
    t_c = int(rng.integers(min(t_e + 6, T - 12), T - 10))
    x, y = src_traj[t_c, a, :2] + rng.normal(0, 0.3 * scene["size"], 2)
    hd = src_traj[min(t_c + 1, T - 1), a, :2] - src_traj[max(t_c - 1, 0), a, :2]
    yaw = math.atan2(hd[1], hd[0]) + math.pi / 2 + float(rng.uniform(-0.6, 0.6))
    s = scene["size"] * float(rng.uniform(0.8, 1.6))
    if kind in ("ball", "disc", "box"):
        return {"kind": kind, "size": s, "pos": [float(x), float(y)], "mass": float(rng.uniform(0.5, 2.0)), "vel": [0, 0], "yaw": yaw}
    if kind in ("block", "post"):  # immovable single obstacle
        return {"kind": kind, "size": s, "pos": [float(x), float(y)], "static": True, "vel": [0, 0], "yaw": yaw}
    if kind == "plank":
        L = float(rng.uniform(4, 8)) * scene["size"]
        return {"kind": kind, "points": [(x - L / 2 * math.cos(yaw), y - L / 2 * math.sin(yaw)), (x + L / 2 * math.cos(yaw), y + L / 2 * math.sin(yaw))]}
    pts, ang = [], yaw
    for s_ in (-1.5, -0.5, 0.5, 1.5):  # bent stroke
        bend = float(rng.uniform(-1.2, 1.2)) * scene["size"]
        pts.append((x + 1.8 * scene["size"] * s_ * math.cos(ang) - bend * math.sin(ang), y + 1.8 * scene["size"] * s_ * math.sin(ang) + bend * math.cos(ang)))
    return {"kind": "stroke", "points": pts}


BOX_DISCS = False  # set per worker from --box-discs (D5): boxes/blocks as 8 discs covering the square


def ins_discs(ins, view, proj, z):
    """Intervention geometry as up to MMAX pixel discs at its insertion pose."""
    if BOX_DISCS and ins.get("kind") in ("box", "block"):
        a, yaw = 0.8 * ins["size"], ins.get("yaw", 0.0)
        out = []
        for dx, dy in ((-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)):
            ox, oy = dx * a / 2, dy * a / 2
            c = np.array([ins["pos"][0] + ox * math.cos(yaw) - oy * math.sin(yaw),
                          ins["pos"][1] + ox * math.sin(yaw) + oy * math.cos(yaw), z])
            out.append((project(view, proj, c), pixel_radius(view, proj, c, a / 2)))
        return out
    if "points" not in ins:
        c = np.array([ins["pos"][0], ins["pos"][1], z])
        r = ins["size"] * (0.8 if ins["kind"] in ("box", "block") else 1.0)
        return [(project(view, proj, c), pixel_radius(view, proj, c, r))]
    out = []
    for (x0, y0), (x1, y1) in zip(ins["points"][:-1], ins["points"][1:]):
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.04))
        for a in np.linspace(0, 1, n, endpoint=False):
            c = np.array([x0 + a * (x1 - x0), y0 + a * (y1 - y0), 0.05])
            out.append((project(view, proj, c), pixel_radius(view, proj, c, 0.035)))
    idx = np.linspace(0, len(out) - 1, min(MMAX, len(out))).round().astype(int)
    return [out[i] for i in idx]


def make(args):
    global BOX_DISCS, CAM_WIDE, SCALE_WIDE
    idx, kinds, seed, box_discs, cam_wide, scale_wide, no_overlap = args
    BOX_DISCS, CAM_WIDE, SCALE_WIDE = box_discs, cam_wide, scale_wide
    rng = np.random.default_rng(seed + idx)
    p.connect(p.DIRECT)
    try:
        for _ in range(30):
            scene = scene_spec(rng)
            cam, view, proj = camera(rng)
            kind = str(rng.choice(kinds))
            t_e = 1 if rng.random() < 0.5 else int(rng.integers(2, 25))
            src, _ = rollout(scene)
            src_pair = LAST_PAIR.transpose(1, 2, 0).copy()  # (n, n, T)
            ins = sample_insertion(kind, rng, src, scene, t_e)
            tgt, ins_tr = rollout(scene, ins, t_e)
            contact = LAST_CONTACT.T.copy()
            tgt_pair = LAST_PAIR.transpose(1, 2, 0).copy()
            if no_overlap and LAST_OVERLAP:  # inserted geometry overlaps a scene object at t_e -> the simulator ejects it
                continue
            effect = float(np.nanmax(np.linalg.norm(tgt[t_e:, :, :2] - src[t_e:, :, :2], axis=-1)))
            if effect < 0.05 and rng.random() > 0.2:
                continue
            n = len(scene["objects"])
            if n > NMAX:
                continue
            src_uv, tgt_uv = project(view, proj, src), project(view, proj, tgt)
            if np.isnan(src_uv[t_e]).any():  # every object must be in view at t_e
                continue
            r_px = [pixel_radius(view, proj, src[t_e, i], scene["objects"][i]["size"]) for i in range(n)]
            op = {"add": 0, "delete": 1, "force": 2}["add" if kind not in ("delete", "force") else kind]
            if op == 0:
                discs = ins_discs(ins, view, proj, 0.05 if "points" in ins else ins["size"])
                if any(np.isnan(c).any() or np.isnan(r) for c, r in discs) or any(np.isnan(r_px)):
                    continue
                op_obj, force_px = -1, np.zeros(2, np.float32)
            else:
                discs, op_obj = [], ins["target"]
                if any(np.isnan(r_px)) or t_e + 1 >= T or (op == 1 and n < 2):  # a delete needs someone left to react
                    continue
                if op == 2:  # image-space velocity change of the pushed object at t_e (px/frame)
                    force_px = ((tgt_uv[t_e + 1, op_obj] - tgt_uv[t_e, op_obj]) - (src_uv[t_e + 1, op_obj] - src_uv[t_e, op_obj])).astype(np.float32)
                    if np.isnan(force_px).any():
                        continue
                else:
                    force_px = np.zeros(2, np.float32)
            return {"src_uv": src_uv.transpose(1, 0, 2).astype(np.float32), "tgt_uv": tgt_uv.transpose(1, 0, 2).astype(np.float32),
                    "r_px": np.array(r_px, np.float32), "discs": np.array([[c[0], c[1], r] for c, r in discs], np.float32).reshape(-1, 3),
                    "op": op, "op_obj": op_obj, "force_px": force_px, "contact": contact,
                    "src_pair": src_pair, "tgt_pair": tgt_pair,
                    "static": "points" in ins or bool(ins.get("static")), "ins_uv": project(view, proj, ins_tr).astype(np.float32), "t_e": t_e,
                    "params": param_vector(scene, cam, ins, kind), "obj_mass": np.array([o["mass"] for o in scene["objects"]], np.float32),
                    "meta": {"kind": kind, "obj_kind": scene["kind"], "rest": scene["mat"]["rest"], "walls": "walls" in scene,
                             "effect_m": effect, "cam": cam}}
        return None
    finally:
        p.disconnect()


def pack(samples):
    S = len(samples)
    out = {"src_uv": np.full((S, NMAX, T, 2), np.nan, np.float32), "tgt_uv": np.full((S, NMAX, T, 2), np.nan, np.float32),
           "r_px": np.zeros((S, NMAX), np.float32), "obj_mask": np.zeros((S, NMAX), bool),
           "discs": np.zeros((S, MMAX, 3), np.float32), "disc_mask": np.zeros((S, MMAX), bool),
           "static": np.zeros(S, bool), "ins_uv": np.full((S, T, 2), np.nan, np.float32), "t_e": np.zeros(S, np.int32),
           "params": np.zeros((S, len(PARAM_NAMES)), np.float32), "obj_mass": np.zeros((S, NMAX), np.float32),
           "op": np.zeros(S, np.int8), "op_obj": np.full(S, -1, np.int8), "force_px": np.zeros((S, 2), np.float32),
           "contact": np.zeros((S, NMAX, T), bool),
           "src_pair": np.zeros((S, NMAX, NMAX, T), bool), "tgt_pair": np.zeros((S, NMAX, NMAX, T), bool)}
    for i, s in enumerate(samples):
        n, m = len(s["r_px"]), len(s["discs"])
        out["src_uv"][i, :n], out["tgt_uv"][i, :n], out["r_px"][i, :n], out["obj_mask"][i, :n] = s["src_uv"], s["tgt_uv"], s["r_px"], True
        out["discs"][i, :m], out["disc_mask"][i, :m] = s["discs"], True
        out["static"][i], out["ins_uv"][i], out["t_e"][i] = s["static"], s["ins_uv"], s["t_e"]
        out["params"][i], out["obj_mass"][i, :n] = s["params"], s["obj_mass"]
        out["op"][i], out["op_obj"][i], out["force_px"][i] = s.get("op", 0), s.get("op_obj", -1), s.get("force_px", np.zeros(2))
        if "contact" in s:
            out["contact"][i, :n] = s["contact"]
        if "src_pair" in s:
            out["src_pair"][i, :n, :n], out["tgt_pair"][i, :n, :n] = s["src_pair"], s["tgt_pair"]
    out["meta"] = np.frombuffer(json.dumps([s["meta"] for s in samples]).encode(), np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--per-shard", type=int, default=5000)
    ap.add_argument("--kinds", default="ball,disc,box,plank")
    ap.add_argument("--seed", type=int, default=7001)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--box-discs", action="store_true", help="D5: encode box/block interventions as 8 discs")
    ap.add_argument("--cam-wide", action="store_true", help="C-cam: camera pitch to -8 deg, distance to 6 m")
    ap.add_argument("--scale-wide", action="store_true", help="C-scale: object size to 0.20 m")
    ap.add_argument("--no-overlap", action="store_true", help="round 4: reject insertions that overlap / touch a scene object at t_e")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    kinds = a.kinds.split(",")
    with mp.Pool(a.workers) as pool:
        for sh, s0 in enumerate(range(0, a.count, a.per_shard)):
            jobs = [(i, kinds, a.seed, a.box_discs, a.cam_wide, a.scale_wide, a.no_overlap) for i in range(s0, min(s0 + a.per_shard, a.count))]
            got = [r for r in pool.imap(make, jobs, chunksize=16) if r is not None]
            np.savez_compressed(a.out / f"shard_{sh:03d}.npz", **pack(got))
            print(f"shard {sh}: {len(got)}/{len(jobs)} kept", flush=True)


if __name__ == "__main__":
    main()
