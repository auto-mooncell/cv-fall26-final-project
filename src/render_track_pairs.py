"""TRK-Render: photorealistic counterfactual pairs for tracker-in-the-loop evaluation (round 2, option A).

Per case: a scene and intervention sampled exactly like src/gen_track_pairs.py (same sampler, camera model,
kinds), simulated twice in PyBullet with full 3D poses, then both rollouts rendered with Blender Cycles (bpy):
CC0 Poly Haven HDRI lighting and floor textures (assets/cc0), random PBR object materials, the PyBullet camera
reproduced from its view matrix, 640x360, 96 frames at 24 fps. Frames go to node-local temp storage and are
encoded to mp4 (few files on /scratch). Saved per case in OUT/<split>/case_XXXX/: source.mp4, target.mp4,
gt.npz (projected 2D tracks in the 1280x720 frame used everywhere else: src_uv, tgt_uv (N,T,2), ins_uv (T,2),
r_px, discs (M,3), static, t_e, kind) and meta.json.

  python src/render_track_pairs.py --out data/trk_render --split dev --start 0 --count 50 --seed 11001
"""
from __future__ import annotations

import argparse
import colorsys
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_track_pairs as G  # noqa: E402

ASSETS = Path("/path/to/project/assets/cc0")
RW, RH = 640, 360


def rollout_poses(scene, ins=None, t_e=0):
    """Like G.rollout, plus orientations; returns obj pos (T,N,3), quat (T,N,4), ins pos/quat lists per body."""
    ids = G.build(scene)
    T = G.T
    pos = np.zeros((T, len(ids), 3))
    quat = np.zeros((T, len(ids), 4))
    ins_ids, ins_pos, ins_quat, removed = [], None, None, None
    for t in range(T):
        if ins is not None and t == t_e:
            if ins["kind"] in ("delete", "force"):  # round 3 operations on existing bodies
                removed = G.apply_op(ins, ids)
            else:
                ins_ids = G.insert_bodies(ins, scene["mat"])
                ins_pos = np.full((T, len(ins_ids), 3), np.nan)
                ins_quat = np.zeros((T, len(ins_ids), 4))
        for i, b in enumerate(ids):
            if i == removed:
                pos[t, i], quat[t, i] = np.nan, (0, 0, 0, 1)
                continue
            pp, qq = p.getBasePositionAndOrientation(b)
            pos[t, i], quat[t, i] = pp, qq
        for i, b in enumerate(ins_ids):
            pp, qq = p.getBasePositionAndOrientation(b)
            ins_pos[t, i], ins_quat[t, i] = pp, qq
        for _ in range(G.SUB):
            p.stepSimulation()
    return pos, quat, ins_pos, ins_quat


OOD_AXES = ("camera", "scale", "speed", "material")


def apply_ood(axis, scene, cam, rng):
    """Push exactly one axis beyond the training ranges of gen_track_pairs (TRK-OOD, EXPERIMENTS.md C1).
    Returns (scene, cam, view, proj) or None if the modified scene is invalid (overlaps)."""
    if axis == "camera":
        cam = {**cam, "pitch": float(rng.uniform(-15, -8)), "dist": float(rng.uniform(4.0, 6.0))}
    elif axis == "scale":
        new = float(rng.uniform(0.13, 0.20))
        f = new / scene["size"]
        for o in scene["objects"]:
            o["size"] *= f
        scene["size"] = new
        objs = scene["objects"]
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                if math.hypot(objs[i]["pos"][0] - objs[j]["pos"][0], objs[i]["pos"][1] - objs[j]["pos"][1]) < 2.2 * (objs[i]["size"] + objs[j]["size"]) / 2 * 2:
                    return None
    elif axis == "speed":
        for o in scene["objects"]:
            sp = math.hypot(*o["vel"])
            if sp > 0:
                v = float(rng.uniform(2.6, 4.0))
                o["vel"] = [o["vel"][0] / sp * v, o["vel"][1] / sp * v]
    elif axis == "material":
        scene["mat"] = {**scene["mat"], "rest": float(rng.uniform(0.02, 0.08)), "damp": float(rng.uniform(0.6, 1.2))}
    view = np.array(p.computeViewMatrixFromYawPitchRoll(cam["target"], cam["dist"], cam["yaw"], cam["pitch"], 0, 2)).reshape(4, 4).T
    proj = np.array(p.computeProjectionMatrixFOV(cam["fov"], G.W / G.H, 0.05, 30)).reshape(4, 4).T
    return scene, cam, view, proj


def sample_case(idx, kinds, seed, ood=False):
    rng = np.random.default_rng(seed + idx)
    p.connect(p.DIRECT)
    try:
        for _ in range(40):
            scene = G.scene_spec(rng)
            cam, view, proj = G.camera(rng)
            axis = None
            if ood:
                axis = OOD_AXES[int(rng.integers(len(OOD_AXES)))]
                res = apply_ood(axis, scene, cam, rng)
                if res is None:
                    continue
                scene, cam, view, proj = res
            kind = str(rng.choice(kinds))
            t_e = 1 if rng.random() < 0.5 else int(rng.integers(2, 25))
            spos, squat, _, _ = rollout_poses(scene)
            ins = G.sample_insertion(kind, rng, spos, scene, t_e)
            tpos, tquat, ipos, iquat = rollout_poses(scene, ins, t_e)
            effect = float(np.nanmax(np.linalg.norm(tpos[t_e:, :, :2] - spos[t_e:, :, :2], axis=-1)))
            if effect < 0.05 and rng.random() > 0.2:
                continue
            n = len(scene["objects"])
            src_uv, tgt_uv = G.project(view, proj, spos), G.project(view, proj, tpos)
            if np.isnan(src_uv[t_e]).any() or n > G.NMAX:
                continue
            r_px = [G.pixel_radius(view, proj, spos[t_e, i], scene["objects"][i]["size"]) for i in range(n)]
            op = {"delete": 1, "force": 2}.get(kind, 0)
            force_px = np.zeros(2, np.float32)
            if op:
                discs = []
                if any(np.isnan(r_px)) or (op == 1 and n < 2) or t_e + 1 >= G.T:
                    continue
                k = ins["target"]
                if op == 2:
                    force_px = ((tgt_uv[t_e + 1, k] - tgt_uv[t_e, k]) - (src_uv[t_e + 1, k] - src_uv[t_e, k])).astype(np.float32)
                    if np.isnan(force_px).any():
                        continue
                ins_uv = np.full((G.T, 2), np.nan)
            else:
                discs = G.ins_discs(ins, view, proj, 0.05 if "points" in ins else ins["size"])
                if any(np.isnan(c).any() or np.isnan(r) for c, r in discs) or any(np.isnan(r_px)):
                    continue
                ins_uv = G.project(view, proj, np.nanmean(ipos, axis=1))
            return {"scene": scene, "cam": cam, "view": view, "proj": proj, "ins": ins, "kind": kind, "t_e": t_e,
                    "spos": spos, "squat": squat, "tpos": tpos, "tquat": tquat, "ipos": ipos, "iquat": iquat,
                    "src_uv": src_uv.transpose(1, 0, 2), "tgt_uv": tgt_uv.transpose(1, 0, 2), "ins_uv": ins_uv,
                    "r_px": np.array(r_px, np.float32), "discs": np.array([[c[0], c[1], r] for c, r in discs], np.float32).reshape(-1, 3),
                    "op": op, "op_obj": ins.get("target", -1), "force_px": force_px,
                    "static": "points" in ins or bool(ins.get("static")), "effect_m": effect, "rng": rng, "ood_axis": axis}
        return None
    finally:
        p.disconnect()


# ---------------------------------------------------------------- blender
def setup_device(bpy):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == dev_type]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == dev_type
                return dev_type
        except Exception:  # noqa: BLE001
            continue
    return "CPU"


def material(bpy, name, rng, textures, tex_prob=0.35):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    if textures and rng.random() < tex_prob:
        t = textures[int(rng.integers(len(textures)))]
        img = m.node_tree.nodes.new("ShaderNodeTexImage")
        img.image = bpy.data.images.load(str(ASSETS / t["diff"]), check_existing=True)
        m.node_tree.links.new(img.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        r, g, b = colorsys.hsv_to_rgb(float(rng.random()), float(rng.uniform(0.2, 0.9)), float(rng.uniform(0.15, 0.95)))
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1)
    bsdf.inputs["Roughness"].default_value = float(rng.uniform(0.15, 0.8))
    return m


def add_shape(bpy, kind, dims, mat):
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=dims[0], segments=48, ring_count=24)
        bpy.ops.object.shade_smooth()
    elif kind == "disc":
        bpy.ops.mesh.primitive_cylinder_add(radius=dims[0], depth=dims[1], vertices=48)
    else:  # box with half extents dims
        bpy.ops.mesh.primitive_cube_add(size=1)
        bpy.context.object.scale = (2 * dims[0], 2 * dims[1], 2 * dims[2])
        bpy.ops.object.transform_apply(scale=True)
    obj = bpy.context.object
    obj.data.materials.append(mat)
    obj.rotation_mode = "QUATERNION"
    return obj


def shape_of(o):
    k, s = o["kind"], o.get("size", 0.0)
    if k in ("sphere", "ball"):
        return "sphere", (s,)
    if k in ("disc", "post"):
        return "disc", (s, 0.5 * s)
    return "box", (0.8 * s, 0.8 * s, 0.8 * s)


def render_video(bpy, case, which, out_mp4, samples, device, man, rng_seed):
    import imageio.v3 as iio
    rng = np.random.default_rng(rng_seed)  # same materials/lighting for source and target
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "GPU" if device != "CPU" else "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = RW, RH
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    # world: HDRI
    world = bpy.data.worlds.new("w")
    sc.world = world
    world.use_nodes = True
    env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    h = man["hdri"][int(rng.integers(len(man["hdri"])))]
    env.image = bpy.data.images.load(str(ASSETS / h["file"]))
    mapn = world.node_tree.nodes.new("ShaderNodeMapping")
    coord = world.node_tree.nodes.new("ShaderNodeTexCoord")
    mapn.inputs["Rotation"].default_value[2] = float(rng.uniform(0, 2 * math.pi))
    world.node_tree.links.new(coord.outputs["Generated"], mapn.inputs["Vector"])
    world.node_tree.links.new(mapn.outputs["Vector"], env.inputs["Vector"])
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Strength"].default_value = float(rng.uniform(0.6, 1.5))
    world.node_tree.links.new(env.outputs["Color"], bg.inputs["Color"])
    # floor
    bpy.ops.mesh.primitive_plane_add(size=12)
    floor = bpy.context.object
    fm = bpy.data.materials.new("floor")
    fm.use_nodes = True
    t = man["textures"][int(rng.integers(len(man["textures"])))]
    img = fm.node_tree.nodes.new("ShaderNodeTexImage")
    img.image = bpy.data.images.load(str(ASSETS / t["diff"]))
    mp = fm.node_tree.nodes.new("ShaderNodeMapping")
    tc = fm.node_tree.nodes.new("ShaderNodeTexCoord")
    mp.inputs["Scale"].default_value = (float(rng.uniform(2, 6)),) * 3
    fm.node_tree.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    fm.node_tree.links.new(mp.outputs["Vector"], img.inputs["Vector"])
    fm.node_tree.links.new(img.outputs["Color"], fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    floor.data.materials.append(fm)
    scene = case["scene"]
    if scene.get("walls"):
        x0, x1, y0, y1 = scene["walls"]
        wm = material(bpy, "wall", rng, man["textures"], tex_prob=0.6)
        for cx, cy, hx, hy in (((x0 + x1) / 2, y0, (x1 - x0) / 2, 0.03), ((x0 + x1) / 2, y1, (x1 - x0) / 2, 0.03),
                               (x0, (y0 + y1) / 2, 0.03, (y1 - y0) / 2), (x1, (y0 + y1) / 2, 0.03, (y1 - y0) / 2)):
            w = add_shape(bpy, "box", (hx, hy, 0.05), wm)
            w.location = (cx, cy, 0.05)
    # objects (materials drawn in a fixed order so both videos match)
    objs = []
    for i, o in enumerate(scene["objects"]):
        k, dims = shape_of(o)
        objs.append(add_shape(bpy, k, dims, material(bpy, f"o{i}", rng, man["textures"])))
    ins = case["ins"]
    ins_mat = material(bpy, "ins", rng, man["textures"])
    ins_objs = []
    if which == "target" and ins["kind"] not in ("delete", "force"):
        if "points" in ins:
            for (xa, ya), (xb, yb) in zip(ins["points"][:-1], ins["points"][1:]):
                ins_objs.append(add_shape(bpy, "box", (math.hypot(xb - xa, yb - ya) / 2, 0.025, 0.05), ins_mat))
        else:
            k, dims = shape_of({"kind": {"ball": "sphere", "disc": "disc", "box": "box", "block": "box", "post": "disc"}[ins["kind"]],
                                "size": ins["size"]})
            ins_objs.append(add_shape(bpy, k, dims, ins_mat))
    # camera from the PyBullet view matrix (OpenGL convention == Blender camera convention)
    import mathutils
    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = math.radians(case["cam"]["fov"])
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    cam.matrix_world = mathutils.Matrix(np.linalg.inv(case["view"]).tolist())
    sc.camera = cam
    pos = case["spos"] if which == "source" else case["tpos"]
    quat = case["squat"] if which == "source" else case["tquat"]
    tmp = Path(tempfile.mkdtemp(prefix="trk_", dir=os.environ.get("TMPDIR", "/tmp")))
    frames = []
    try:
        for f in range(G.T):
            for i, ob in enumerate(objs):
                if np.isnan(pos[f, i]).any():  # deleted from t_e on
                    ob.hide_render = True
                    continue
                ob.hide_render = False
                ob.location = pos[f, i]
                qx, qy, qz, qw = quat[f, i]
                ob.rotation_quaternion = (qw, qx, qy, qz)
            for i, ob in enumerate(ins_objs):
                vis = f >= case["t_e"] and not np.isnan(case["ipos"][f, i]).any()
                ob.hide_render = not vis
                if vis:
                    ob.location = case["ipos"][f, i]
                    qx, qy, qz, qw = case["iquat"][f, i]
                    ob.rotation_quaternion = (qw, qx, qy, qz)
            sc.render.filepath = str(tmp / f"{f:03d}.png")
            bpy.ops.render.render(write_still=True)
            frames.append(iio.imread(tmp / f"{f:03d}.png")[..., :3])
        iio.imwrite(out_mp4, np.stack(frames), fps=G.FPS, codec="libx264", quality=8, macro_block_size=1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return h["name"], t["name"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11001)
    ap.add_argument("--kinds", default="ball,disc,box,plank,block,post,stroke")
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--ood", action="store_true", help="TRK-OOD: shift one scene axis beyond the training ranges")
    a = ap.parse_args()
    import bpy
    device = setup_device(bpy)
    print("cycles device:", device, flush=True)
    man = json.loads((ASSETS / "manifest.json").read_text())
    kinds = a.kinds.split(",")
    for idx in range(a.start, a.start + a.count):
        d = a.out / a.split / f"case_{idx:04d}"
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        case = sample_case(idx, kinds, a.seed, a.ood)
        if case is None:
            print("no case", idx, flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        look = int(case["rng"].integers(1 << 30))
        for which in ("source", "target"):
            hdri, floor = render_video(bpy, case, which, d / f"{which}.mp4", a.samples, device, man, look)
        np.savez_compressed(d / "gt.npz", src_uv=case["src_uv"].astype(np.float32), tgt_uv=case["tgt_uv"].astype(np.float32),
                            ins_uv=case["ins_uv"].astype(np.float32), r_px=case["r_px"], discs=case["discs"],
                            static=np.bool_(case["static"]), t_e=np.int32(case["t_e"]), op=np.int8(case["op"]),
                            op_obj=np.int8(case["op_obj"]), force_px=case["force_px"])
        meta = {"idx": idx, "split": a.split, "kind": case["kind"], "t_e": case["t_e"], "static": case["static"], "ood_axis": case["ood_axis"],
                "effect_m": case["effect_m"], "obj_kind": case["scene"]["kind"], "rest": case["scene"]["mat"]["rest"],
                "walls": "walls" in case["scene"], "cam": case["cam"], "hdri": hdri, "floor": floor,
                "seconds": round(time.time() - t0, 1), "device": device, "samples": a.samples}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        print(meta, flush=True)


if __name__ == "__main__":
    main()
