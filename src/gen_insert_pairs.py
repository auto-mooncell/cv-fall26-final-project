"""Paired insertion data for the SFT smoke test (PyBullet, CPU).

Each sample is one compressed .npz holding, at H x W x T:
  source  -- the scene without the intervention,
  target  -- the same scene (same initial state) with an object inserted at frame t_e,
  cond    -- the source video with the inserted object "naively pasted": cut from target[t_e] with the
             segmentation mask and frozen there for every frame >= t_e (what an editor is given),
plus t_e, the inserted-object mask at t_e, per-object trajectories for both rollouts, and metadata.

The insertion point is sampled on a moving ball's future source path so that the insertion has a
consequence; a sample is kept only if some pre-existing object's trajectory moves away from its source
trajectory by more than `--min-effect` metres. Insertion kinds: ball, box, plank (training mechanisms)
and stroke (a bent polyline barrier made of thin segments; held out for testing).

With --real-textures DIR (v3, implies --randomize) most objects, insertions and half of the floors carry a
real-image crop from DIR (src/build_texture_bank.py), so an object's look is specific to the clip and the
editor can only reproduce it by copying it from the input, not by drawing from a synthetic palette.

With --realistic DIR (v6, implies --randomize; DIR from src/build_real_bank.py) the floor is a real photo of a
floor / table (a CO3D background region) composited in screen space: the simulator floor is rendered plain white
with lighting and shadows, and that shading multiplies the photo, so there is no texture tiling and shadows fall on
the photo. Balls carry crops of real round objects, boxes / planks / strokes crops of real box-like objects, and the
camera is closer so objects are larger in the frame. Other modes draw exactly the same random numbers as before.

Usage: gen_insert_pairs.py --out DIR --start 0 --count 100 --kinds ball,box,plank [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

FPS, SUBSTEPS = 12, 20  # 240 Hz physics
import os as _os
SPEED_SCALE = float(_os.environ.get("PAIR_SPEED_SCALE", "1"))  # round 10 diagnosis: slower actors (same RNG draws)
T, W, H = 49, 480, 272
PALETTE = [(220, 60, 50), (40, 120, 220), (240, 200, 40), (60, 180, 90), (170, 80, 200),
           (240, 140, 40), (30, 30, 30), (230, 230, 230), (120, 70, 40), (0, 170, 170)]


RANDOMIZE = False  # set per worker from --randomize (appearance domain randomisation, v1)
TEXTURES: list[str] = []  # set per worker from --real-textures (v3)
REAL: dict = {}  # set per worker from --realistic (v6): backdrops / round / boxy image lists, white texture


def color(rng):
    if RANDOMIZE:
        import colorsys
        r, g, b = colorsys.hsv_to_rgb(float(rng.random()), float(rng.uniform(0.2, 1.0)), float(rng.uniform(0.15, 1.0)))
        return [r, g, b, 1.0]
    return [c / 255 for c in PALETTE[rng.integers(len(PALETTE))]] + [1.0]


def skin(rng, o: dict, p_tex: float = 0.7, kind: str | None = None) -> dict:
    """With --real-textures, give object spec `o` a real-image texture (white base colour) with prob p_tex.
    With --realistic, balls get a real round-object crop and other kinds a box-like-object crop (prob 0.85)."""
    if REAL:
        if rng.random() < 0.85:
            bank = REAL["round"] if (kind or o.get("kind")) == "ball" else REAL["boxy"]
            o["texture"] = bank[int(rng.integers(len(bank)))]
            o["rgba"] = [1.0, 1.0, 1.0, 1.0]
        return o
    if TEXTURES and rng.random() < p_tex:
        o["texture"] = TEXTURES[int(rng.integers(len(TEXTURES)))]
        o["rgba"] = [1.0, 1.0, 1.0, 1.0]
    return o


def apply_texture(body: int, spec: dict) -> None:
    if spec.get("texture"):
        p.changeVisualShape(body, -1, textureUniqueId=p.loadTexture(spec["texture"]), rgbaColor=[1, 1, 1, 1])


def make_texture(rng, path: Path) -> None:
    """Random floor texture: checker, stripes, smooth noise or flat, with random colours and scale."""
    import cv2
    n = 256
    c1 = (rng.random(3) * 255).astype(np.float32)
    c2 = (rng.random(3) * 255).astype(np.float32)
    yy, xx = np.mgrid[:n, :n]
    kind = int(rng.integers(4))
    if kind == 0:
        k = int(rng.choice([8, 16, 32, 64]))
        t = ((xx // k + yy // k) % 2)[..., None].astype(np.float32)
    elif kind == 1:
        k = int(rng.choice([6, 12, 24, 48])); ang = rng.uniform(0, np.pi)
        t = ((np.cos(ang) * xx + np.sin(ang) * yy) // k % 2)[..., None].astype(np.float32)
    elif kind == 2:
        g = rng.random((int(rng.integers(4, 32)),) * 2).astype(np.float32)
        t = cv2.resize(g, (n, n), interpolation=cv2.INTER_CUBIC)[..., None].clip(0, 1)
    else:
        t = np.zeros((n, n, 1), np.float32) + rng.random() * 0.2
    img = c1 * (1 - t) + c2 * t + rng.normal(0, rng.uniform(0, 12), (n, n, 3))
    cv2.imwrite(str(path), img.clip(0, 255).astype(np.uint8))


def make_sphere(r, pos, rgba, mass=1.0, restitution=0.6):
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=r)
    vis = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=rgba)
    b = p.createMultiBody(mass, col, vis, basePosition=pos)
    p.changeDynamics(b, -1, restitution=restitution, lateralFriction=0.3, rollingFriction=0.001)
    return b


def make_box(half, pos, rgba, mass=1.0, yaw=0.0):
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba)
    b = p.createMultiBody(mass, col, vis, basePosition=pos,
                          baseOrientation=p.getQuaternionFromEuler([0, 0, yaw]))
    p.changeDynamics(b, -1, restitution=0.4, lateralFriction=0.5)
    return b


def scene_spec(rng):
    """Initial state shared by source and target: 1-2 rolling actors and 1-2 bystanders."""
    objs = []
    for _ in range(int(rng.integers(1, 3))):
        r = float(rng.uniform(0.08, 0.14))
        x, y = float(rng.uniform(-1.2, -0.6)), float(rng.uniform(-0.6, 0.6))
        speed, ang = float(rng.uniform(1.4, 2.4)) * SPEED_SCALE, float(rng.uniform(-0.35, 0.35))
        objs.append(skin(rng, {"kind": "ball", "r": r, "pos": [x, y, r], "vel": [speed * math.cos(ang), speed * math.sin(ang), 0],
                               "rgba": color(rng), "mass": 1.0}))
    for _ in range(int(rng.integers(1, 3))):
        if rng.random() < 0.5:
            r = float(rng.uniform(0.08, 0.13))
            objs.append(skin(rng, {"kind": "ball", "r": r, "pos": [float(rng.uniform(0.2, 1.0)), float(rng.uniform(-0.7, 0.7)), r],
                                   "vel": [0, 0, 0], "rgba": color(rng), "mass": 1.0}))
        else:
            h = [float(rng.uniform(0.06, 0.12))] * 3
            objs.append(skin(rng, {"kind": "box", "half": h, "pos": [float(rng.uniform(0.2, 1.0)), float(rng.uniform(-0.7, 0.7)), h[2]],
                                   "yaw": float(rng.uniform(0, math.pi)), "vel": [0, 0, 0], "rgba": color(rng), "mass": 0.8}))
    cam = {"yaw": float(rng.uniform(-30, 30)), "pitch": float(rng.uniform(-45, -30)), "dist": float(rng.uniform(2.6, 3.2)),
           "fov": 50.0}
    spec = {"objects": objs, "camera": cam}
    if RANDOMIZE:
        cam["fov"] = float(rng.uniform(40, 62))
        cam["pitch"] = float(rng.uniform(-55, -28))
        spec["light"] = {"dir": [float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)), float(rng.uniform(0.6, 2.0))],
                         "color": [float(x) for x in rng.uniform(0.75, 1.0, 3)],
                         "ambient": float(rng.uniform(0.3, 0.8)), "diffuse": float(rng.uniform(0.3, 0.8)),
                         "specular": float(rng.uniform(0.0, 0.4))}
    if REAL:  # v6: closer camera, larger objects in the frame
        cam["dist"] = float(rng.uniform(2.1, 2.7))
        cam["fov"] = float(rng.uniform(45, 60))
    return spec


def build(spec):
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1 / (FPS * SUBSTEPS))
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    plane = p.loadURDF("plane.urdf")
    p.changeDynamics(plane, -1, lateralFriction=0.5, restitution=0.5)
    if spec.get("backdrop"):  # v6: plain white floor; its shading is applied to the photo in rollout()
        p.changeVisualShape(plane, -1, textureUniqueId=p.loadTexture(REAL["white"]), rgbaColor=[1, 1, 1, 1])
    elif spec.get("floor_texture"):
        p.changeVisualShape(plane, -1, textureUniqueId=p.loadTexture(spec["floor_texture"]), rgbaColor=[1, 1, 1, 1])
    ids = []
    for o in spec["objects"]:
        if o["kind"] == "ball":
            b = make_sphere(o["r"], o["pos"], o["rgba"], o["mass"])
        else:
            b = make_box(o["half"], o["pos"], o["rgba"], o["mass"], o.get("yaw", 0.0))
        apply_texture(b, o)
        p.resetBaseVelocity(b, o["vel"], [0, 0, 0])
        ids.append(b)
    return ids


def insert_object(ins):
    """Create the intervention body/bodies; return their ids."""
    k = ins["kind"]
    if k == "ball":
        out = [make_sphere(ins["r"], ins["pos"], ins["rgba"], mass=ins["mass"])]
    elif k == "box":
        out = [make_box(ins["half"], ins["pos"], ins["rgba"], mass=ins["mass"], yaw=ins["yaw"])]
    elif k == "plank":
        out = [make_box(ins["half"], ins["pos"], ins["rgba"], mass=0.0, yaw=ins["yaw"])]  # static barrier
    elif k == "stroke":  # polyline of static thin segments
        out = []
        for (x0, y0), (x1, y1) in zip(ins["points"][:-1], ins["points"][1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            out.append(make_box([length / 2, 0.025, 0.06], [(x0 + x1) / 2, (y0 + y1) / 2, 0.06], ins["rgba"],
                                mass=0.0, yaw=math.atan2(y1 - y0, x1 - x0)))
    else:
        raise ValueError(k)
    for b in out:
        apply_texture(b, ins)
    return out


def camera(spec):
    c = spec["camera"]
    view = p.computeViewMatrixFromYawPitchRoll([0.0, 0.0, 0.0], c["dist"], c["yaw"], c["pitch"], 0, 2)
    proj = p.computeProjectionMatrixFOV(c.get("fov", 50.0), W / H, 0.05, 20)
    return view, proj


def render(spec, view, proj):
    kw = {}
    if "light" in spec:
        L = spec["light"]
        kw = dict(lightDirection=L["dir"], lightColor=L["color"], lightAmbientCoeff=L["ambient"],
                  lightDiffuseCoeff=L["diffuse"], lightSpecularCoeff=L["specular"], shadow=1)
    return p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER, **kw)


def rollout(spec, ins=None, t_e=0):
    """Simulate T frames; insert `ins` right before frame t_e. Returns rgb, seg, trajectories, inserted ids."""
    ids = build(spec)
    view, proj = camera(spec)
    rgb = np.zeros((T, H, W, 3), np.uint8)
    seg = np.zeros((T, H, W), np.int32)
    traj = np.zeros((T, len(ids), 3), np.float32)
    ins_ids: list[int] = []
    photo = None
    if spec.get("backdrop"):
        import cv2
        photo = cv2.resize(cv2.imread(spec["backdrop"])[..., ::-1], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    for t in range(T):
        if ins is not None and t == t_e:
            ins_ids = insert_object(ins)
        _, _, px, _, sg = render(spec, view, proj)
        rgb[t] = np.asarray(px, np.uint8).reshape(H, W, 4)[..., :3]
        seg[t] = np.asarray(sg, np.int32).reshape(H, W)
        if photo is not None:  # floor pixels: photo x white-floor shading (lighting + shadows)
            floor = seg[t] <= 0  # plane (body 0) or nothing
            lum = rgb[t].astype(np.float32).max(-1)
            if "shade_ref" not in spec:  # fixed once per scene (source rollout, frame 0), reused by the target
                spec["shade_ref"] = float(max(np.percentile(lum[floor], 95), 1.0))
            shade = (rgb[t].astype(np.float32) / spec["shade_ref"]).clip(0, 1.15)
            rgb[t][floor] = (photo[floor] * shade[floor]).clip(0, 255).astype(np.uint8)
        traj[t] = [p.getBasePositionAndOrientation(b)[0] for b in ids]
        for _ in range(SUBSTEPS):
            p.stepSimulation()
    return rgb, seg, traj, ins_ids


def sample_insertion(kind, rng, src_traj, spec, t_e):
    """Place the new object on a moving actor's future source path."""
    actors = [i for i, o in enumerate(spec["objects"]) if np.linalg.norm(o["vel"]) > 0]
    a = int(rng.choice(actors))
    lo = min(t_e + 6, T - 12)
    t_c = int(rng.integers(lo, T - 10))
    x, y, _ = src_traj[t_c, a]
    heading = src_traj[min(t_c + 1, T - 1), a, :2] - src_traj[max(t_c - 1, 0), a, :2]
    yaw = math.atan2(heading[1], heading[0]) + math.pi / 2 + float(rng.uniform(-0.6, 0.6))
    x += float(rng.normal(0, 0.05)); y += float(rng.normal(0, 0.05))
    look = skin(rng, {"rgba": color(rng)}, kind=kind)  # rgba, plus a real-image texture with --real-textures / --realistic
    if kind == "ball":
        r = float(rng.uniform(0.08, 0.14))
        return {"kind": kind, "r": r, "pos": [x, y, r], **look, "mass": float(rng.uniform(0.5, 3.0))}
    if kind == "box":
        h = [float(rng.uniform(0.07, 0.14))] * 3
        return {"kind": kind, "half": h, "pos": [x, y, h[2]], **look, "yaw": yaw, "mass": float(rng.uniform(0.5, 4.0))}
    if kind == "plank":
        half = [float(rng.uniform(0.25, 0.45)), 0.03, 0.06]
        return {"kind": kind, "half": half, "pos": [x, y, 0.06], **look, "yaw": yaw}
    if kind == "stroke":  # bent 3-segment barrier centred on the path point
        pts, ang = [], yaw - math.pi / 2
        for s in (-1.5, -0.5, 0.5, 1.5):
            bend = float(rng.uniform(-0.12, 0.12))
            pts.append((x + 0.18 * s * math.cos(ang) + bend * -math.sin(ang), y + 0.18 * s * math.sin(ang) + bend * math.cos(ang)))
        return {"kind": kind, "points": pts, **look}
    raise ValueError(kind)


def make_pair(args_tuple):
    global RANDOMIZE, TEXTURES, REAL
    idx, out_dir, kinds, min_effect, base_seed, randomize, textures, realistic = args_tuple
    RANDOMIZE = randomize or bool(textures) or bool(realistic)
    TEXTURES = sorted(str(t) for t in Path(textures).glob("*.png")) if textures else []
    if realistic:
        b = Path(realistic)
        REAL = {k: sorted(str(t) for t in (b / k).glob("*.*")) for k in ("backdrops", "round", "boxy")}
        REAL["white"] = str(b / "white.png")
    rng = np.random.default_rng(base_seed + idx)
    tex = Path(out_dir) / f".tex_{idx:05d}.png"
    p.connect(p.DIRECT)
    try:
        for attempt in range(25):
            spec = scene_spec(rng)
            if REAL:
                spec["backdrop"] = REAL["backdrops"][int(rng.integers(len(REAL["backdrops"])))]
            elif TEXTURES and rng.random() < 0.5:
                spec["floor_texture"] = TEXTURES[int(rng.integers(len(TEXTURES)))]
            elif RANDOMIZE:
                make_texture(rng, tex)
                spec["floor_texture"] = str(tex)
            kind = kinds[int(rng.integers(len(kinds)))]
            t_e = 0 if rng.random() < 0.4 else int(rng.integers(4, 17))
            src, _, src_traj, _ = rollout(spec)
            ins = sample_insertion(kind, rng, src_traj, spec, t_e)
            tgt, tgt_seg, tgt_traj, ins_ids = rollout(spec, ins, t_e)
            effect = float(np.linalg.norm(tgt_traj - src_traj, axis=-1)[t_e:].max())
            ins_mask = np.isin(tgt_seg[t_e], ins_ids)
            if effect < min_effect or ins_mask.sum() < 30:
                continue
            cond = src.copy()
            cond[t_e:][:, ins_mask] = tgt[t_e][ins_mask]
            meta = {"idx": idx, "kind": kind, "t_e": t_e, "effect_m": effect, "attempt": attempt,
                    "spec": spec, "insertion": ins, "fps": FPS, "size": [W, H], "frames": T}
            np.savez_compressed(Path(out_dir) / f"pair_{idx:05d}.npz", source=src, target=tgt, cond=cond,
                                t_e=np.int32(t_e), insert_mask=ins_mask, src_traj=src_traj, tgt_traj=tgt_traj,
                                meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
            return {"idx": idx, "kind": kind, "t_e": t_e, "effect_m": round(effect, 3), "attempts": attempt + 1}
        return {"idx": idx, "failed": True}
    finally:
        p.disconnect()
        tex.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--kinds", default="ball,box,plank")
    ap.add_argument("--min-effect", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--randomize", action="store_true", help="appearance domain randomisation (v1)")
    ap.add_argument("--real-textures", type=Path, default=None, help="texture bank dir (v3; implies --randomize)")
    ap.add_argument("--realistic", type=Path, default=None, help="real bank dir from build_real_bank.py (v6; implies --randomize)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, str(a.out), a.kinds.split(","), a.min_effect, a.seed, a.randomize,
             str(a.real_textures) if a.real_textures else None, str(a.realistic) if a.realistic else None)
            for i in range(a.start, a.start + a.count)]
    with mp.Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(make_pair, jobs))
    rows.sort(key=lambda r: r["idx"])
    (a.out / f"index_{a.start:05d}_{a.count}.json").write_text(json.dumps(rows, indent=0))
    ok = [r for r in rows if not r.get("failed")]
    print(f"{len(ok)}/{len(rows)} pairs ok in {a.out}; kinds", {k: sum(r['kind'] == k for r in ok) for k in a.kinds.split(',')})


if __name__ == "__main__":
    main()
