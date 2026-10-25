"""Kubric counterfactual insertion pair (round 12 feasibility; runs inside kubruntu.sif).

Photoreal version of src/gen_insert_pairs.py: Google Scanned Objects (CC-BY 4.0) on a floor dome textured with a
real HDRI (Poly Haven, CC0) that also lights the scene; PyBullet physics, Blender Cycles rendering.
  1. 1-2 dynamic objects slide / tumble across the floor toward 1-2 static bystanders (fixed camera).
  2. Source: simulate frames 1..T, render all frames (rgba + segmentation).
  3. Insertion: a new object placed on a dynamic object's future source path (contact at least 6 frames after t_e);
     every object is reset to its initial state and the scene is simulated again. Before contact nothing differs,
     so only frames >= t_e of the counterfactual are rendered; earlier frames are the source frames.
  4. cond = source with the inserted object's pixels at t_e pasted from t_e on (the editor's input), as in
     gen_insert_pairs.py. Kept only if some pre-existing object moves >= --min-effect away from its source path.
Writes <job-dir>/pair.npz (source, target, cond, t_e, insert_mask, trajectories, meta) and timing.json.
"""
import json
import logging
import time

import bpy  # noqa: F401  (Blender's module; the texture node below needs it)
import kubric as kb
import numpy as np
from kubric.renderer import Blender
from kubric.simulator import PyBullet

parser = kb.ArgumentParser()
parser.add_argument("--kubasic_assets", type=str, default="gs://kubric-public/assets/KuBasic/KuBasic.json")
parser.add_argument("--hdri_assets", type=str, default="gs://kubric-public/assets/HDRI_haven/HDRI_haven.json")
parser.add_argument("--gso_assets", type=str, default="gs://kubric-public/assets/GSO/GSO.json")
parser.add_argument("--spp", type=int, default=64)
parser.add_argument("--min_effect", type=float, default=0.3)
parser.add_argument("--gpu", action="store_true", help="Cycles on CUDA instead of the CPU")
parser.add_argument("--out_npz", type=str, default="", help="write the pair here instead of <job-dir>/pair.npz")
parser.add_argument("--sim_only", action="store_true", help="stop after the insertion search (physics check)")
parser.set_defaults(frame_start=1, frame_end=49, frame_rate=12, step_rate=240, resolution="480x272")
FLAGS = parser.parse_args()

tic = {"start": time.time()}
scene, rng, output_dir, scratch_dir = kb.setup(FLAGS)
simulator = PyBullet(scene, scratch_dir)
renderer = Blender(scene, scratch_dir, use_denoising=True, samples_per_pixel=FLAGS.spp)
if FLAGS.gpu:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "CUDA"
    bpy.context.scene.cycles.device = "GPU"
    print("cycles devices:", [(d.name, d.type, d.use) for d in prefs.devices], flush=True)
kubasic = kb.AssetSource.from_manifest(FLAGS.kubasic_assets)
gso = kb.AssetSource.from_manifest(FLAGS.gso_assets)
hdri_source = kb.AssetSource.from_manifest(FLAGS.hdri_assets)
train_hdri, _ = hdri_source.get_test_split(fraction=0.1)
train_obj, _ = gso.get_test_split(fraction=0.1)
tic["assets_index"] = time.time()

hdri_id = rng.choice(train_hdri)
background_hdri = hdri_source.create(asset_id=hdri_id)
renderer._set_ambient_light_hdri(background_hdri.filename)
dome = kubasic.create(asset_id="dome", name="dome", friction=0.4, restitution=0.3, static=True, background=True)
scene += dome
texture_node = dome.linked_objects[renderer].data.materials[0].node_tree.nodes["Image Texture"]
texture_node.image = bpy.data.images.load(background_hdri.filename)

scene.camera = kb.PerspectiveCamera(focal_length=35., sensor_width=32)
r, az, el = rng.uniform(5.5, 7.0), rng.uniform(-0.5, 0.5) - np.pi / 2, rng.uniform(0.5, 0.85)
scene.camera.position = (-0.8 + r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el))
scene.camera.look_at((-0.8, 0, 0.2))  # centre of the action: movers start at x -3.2..-2.0, bystanders at 0..1.6


def add_object(pos_region, scale_range):
    obj = gso.create(asset_id=rng.choice(train_obj))
    scale = rng.uniform(*scale_range)
    obj.scale = scale / np.max(obj.bounds[1] - obj.bounds[0])
    obj.metadata["scale"] = scale
    scene.add(obj)
    kb.move_until_no_overlap(obj, simulator, spawn_region=pos_region, rng=rng)
    obj.friction, obj.restitution = 0.4, 0.3
    return obj


PARK = (60.0, 60.0, -30.0)  # far outside the dome and the view: a parked object cannot touch or be seen
RES = np.array([int(v) for v in FLAGS.resolution.split("x")], float)

statics = [add_object([(0.0, -1.2, 0.2), (1.6, 1.2, 0.8)], (0.6, 1.1)) for _ in range(rng.randint(1, 3))]
dynamics = [add_object([(-3.2, -1.2, 0.2), (-2.0, 1.2, 0.8)], (0.5, 0.9)) for _ in range(rng.randint(1, 3))]
ins = gso.create(asset_id=rng.choice(train_obj))
ins.scale = rng.uniform(0.5, 0.9) / np.max(ins.bounds[1] - ins.bounds[0])
ins.friction, ins.restitution, ins.mass = 0.4, 0.3, float(rng.uniform(1.0, 4.0))
scene.add(ins)
ins.position = PARK
simulator.run(frame_start=-40, frame_end=0)  # let everything settle on the floor (Kubric's simulator, once)
T = FLAGS.frame_end
STEPS = FLAGS.step_rate // FLAGS.frame_rate
movers = statics + dynamics
init = {o: [np.array(o.position, float), np.array(o.quaternion, float), np.zeros(3), np.zeros(3)] for o in movers}
for o in dynamics:
    target = np.array(rng.choice(statics).position)[:2] + rng.normal(0, 0.4, 2)
    d = target - init[o][0][:2]
    init[o][2] = np.r_[d / np.linalg.norm(d) * rng.uniform(3.5, 5.5), 0.0]

# Counterfactual physics runs in a separate PyBullet world that is rebuilt from scratch for every simulation (same
# URDFs, scales, engine parameters and setters as Kubric's simulator). Replaying Kubric's own world from saveState is
# not exact: some solver state (contact points) survives restoreState, and tumbling objects amplify 1e-5 into ~1 unit
# by the end of the clip, so unaffected objects would drift in the counterfactual. A fresh world is bit-reproducible.
import pybullet as _pbm  # noqa: E402
from pybullet_utils import bullet_client  # noqa: E402

PB = bullet_client.BulletClient(connection_mode=_pbm.DIRECT)


def _close_pb():  # disconnect before interpreter teardown (BulletClient.__del__ fails late)
    PB.disconnect()
    PB._client = -1


import atexit  # noqa: E402
atexit.register(_close_pb)


def _wxyz_to_xyzw(q):
    return [q[1], q[2], q[3], q[0]]


def build():
    """Fresh world: floor dome, original objects at their initial state, inserted object parked."""
    PB.resetSimulation()
    PB.setPhysicsEngineParameter(restitutionVelocityThreshold=0., warmStartingFactor=0., useSplitImpulse=True,
                                 contactSlop=0., enableConeFriction=False, deterministicOverlappingPairs=True)
    PB.setGravity(*scene.gravity)
    PB.setTimeStep(1.0 / FLAGS.step_rate)
    ids = {}
    for o in [dome] + movers + [ins]:
        idx = PB.loadURDF(str(o.simulation_filename), useFixedBase=o.static, globalScaling=o.scale[0], useMaximalCoordinates=True)
        PB.changeDynamics(idx, -1, contactProcessingThreshold=0, lateralFriction=o.friction, restitution=o.restitution)
        if not o.static:
            PB.changeDynamics(idx, -1, mass=o.mass)
        ids[o] = idx
    for o in movers:
        p, q, v, w = init[o]
        PB.resetBasePositionAndOrientation(ids[o], p.tolist(), _wxyz_to_xyzw(q))
        PB.resetBaseVelocity(ids[o], v.tolist(), w.tolist())
    PB.resetBasePositionAndOrientation(ids[ins], list(PARK), [0, 0, 0, 1])
    return ids


def simulate(at=None, t_e=0):
    """Simulate frames 0..T-1 in a fresh world; the inserted object is parked, or placed at `at` (at rest) right before
    frame t_e is recorded. Returns {object: (positions (T, 3), quaternions wxyz (T, 4))} for movers and the insertion."""
    ids = build()
    rec = {o: ([], []) for o in movers + [ins]}
    for f in range(T):
        if at is not None and f == t_e:
            PB.resetBasePositionAndOrientation(ids[ins], list(at), [0, 0, 0, 1])
            PB.resetBaseVelocity(ids[ins], [0, 0, 0], [0, 0, 0])
        for o, idx in ids.items():
            if o in rec:
                pos, quat = PB.getBasePositionAndOrientation(idx)
                rec[o][0].append(pos)
                rec[o][1].append([quat[3], quat[0], quat[1], quat[2]])
        for _ in range(STEPS):
            PB.stepSimulation()
    return {o: (np.array(a), np.array(b)) for o, (a, b) in rec.items()}


def positions(anim):
    return np.stack([anim[o][0] for o in movers], 1)  # (T, n, 3)


def to_keyframes(anim):
    """Write a simulated animation into Kubric keyframes (frames 1..T) for the renderer."""
    for o, (pos, quat) in anim.items():
        for f in range(T):
            o.position, o.quaternion = tuple(pos[f]), tuple(quat[f])
            o.keyframe_insert("position", f + 1)
            o.keyframe_insert("quaternion", f + 1)


tic["scene"] = time.time()


def in_view(p, margin=0.1):
    """World point inside the central (1 - 2 margin) part of the image."""
    uv = np.asarray(scene.camera.project_point(np.asarray(p, float)))[:2]
    if np.abs(uv).max() > 2:  # pixel units
        uv = uv / RES
    return bool(np.all(uv > margin) and np.all(uv < 1 - margin))


# Search the placement with physics only: frames up to t_e identical to the source, some original object moves
# >= min_effect away from its source path.
t_e = 0 if rng.rand() < 0.4 else int(rng.randint(4, 17))  # drawn once per scene, so the t_e mix is kept
src_anim = simulate(None, t_e)
src_traj = positions(src_anim)
solver_noise = float(np.abs(positions(simulate(None, t_e)) - src_traj).max())  # reproducibility (should be 0)
h = (ins.bounds[1][2] - ins.bounds[0][2]) / 2 + 0.01
for attempt in range(25):
    a = int(rng.randint(len(statics), len(movers)))
    t_c = int(rng.randint(min(t_e + 6, T - 12), T - 10))
    x, y, _ = src_traj[t_c, a]
    if not (in_view((x, y, 0.2)) and in_view(src_traj[t_e, a])):
        continue  # the insertion point or the mover at t_e would be outside the frame
    at = (x + rng.normal(0, 0.08), y + rng.normal(0, 0.08), h)
    tgt_anim = simulate(at, t_e)
    tgt_traj = positions(tgt_anim)
    pre = float(np.abs(tgt_traj[:t_e + 1] - src_traj[:t_e + 1]).max())
    effect = float(np.linalg.norm(tgt_traj - src_traj, axis=-1)[t_e:].max())
    logging.info("attempt %d: t_e %d t_c %d pre %.6f effect %.3f", attempt, t_e, t_c, pre, effect)
    if pre < 1e-6 and effect >= FLAGS.min_effect:
        break
else:
    raise SystemExit(f"no valid insertion in 25 attempts (t_e {t_e}, source reproducibility {solver_noise:.6f})")
tic["search"] = time.time()
if FLAGS.sim_only:
    print(json.dumps({"seed": FLAGS.seed, "t_e": t_e, "attempts": attempt + 1, "pre": pre, "effect": effect,
                      "solver_noise": solver_noise}))
    raise SystemExit(0)

to_keyframes(src_anim)  # source keyframes (inserted object parked)
src = renderer.render(return_layers=("rgba", "segmentation"))
tic["render_source"] = time.time()
to_keyframes(tgt_anim)  # counterfactual keyframes
tgt = renderer.render(frames=range(t_e + 1, T + 1), return_layers=("rgba", "segmentation"))
tic["render_target"] = time.time()

source = src["rgba"][..., :3]
# postprocess reads every frame in the scratch folder: frames < t_e are still the source renders
target = tgt["rgba"][..., :3]
assert target.shape == source.shape and np.array_equal(target[:t_e], source[:t_e])
new_ids = set(np.unique(tgt["segmentation"][t_e])) - set(np.unique(src["segmentation"][t_e]))  # the inserted object
ins_mask = np.isin(tgt["segmentation"][t_e, ..., 0], list(new_ids))
cond = source.copy()
cond[t_e:][:, ins_mask] = target[t_e][ins_mask]
meta = {"kind": "gso", "seed": FLAGS.seed, "hdri": hdri_id, "statics": [o.asset_id for o in statics],
        "dynamics": [o.asset_id for o in dynamics], "insertion": ins.asset_id, "t_e": t_e, "t_c": t_c, "effect": effect,
        "insert_px": int(ins_mask.sum()), "search_attempts": attempt + 1, "pre_insertion_max_dev": pre,
        "solver_noise": solver_noise,
        "spp": FLAGS.spp, "resolution": FLAGS.resolution, "frames": T, "fps": FLAGS.frame_rate}
# Per-object instance masks (round 17): 0 = background, k = (statics + dynamics + [insertion])[k - 1]
objs = movers + [ins]
src_seg = kb.adjust_segmentation_idxs(src["segmentation"], scene.assets, objs)[..., 0].astype(np.uint8)
tgt_seg = kb.adjust_segmentation_idxs(tgt["segmentation"], scene.assets, objs)[..., 0].astype(np.uint8)
meta["seg_objects"] = [o.asset_id for o in objs]  # id k -> name; the last one is the inserted object
np.savez_compressed(FLAGS.out_npz or (output_dir / "pair.npz"), source=source, target=target, cond=cond, t_e=np.int32(t_e),
                    insert_mask=ins_mask, src_traj=src_traj, tgt_traj=tgt_traj, src_seg=src_seg, tgt_seg=tgt_seg,
                    meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
keys = list(tic)
timing = {k: round(tic[k] - tic[keys[i - 1]], 1) for i, k in enumerate(keys) if i}
timing["total"] = round(time.time() - tic["start"], 1)
timing["frames_rendered"] = T + (T - t_e)
(output_dir / "timing.json").write_text(json.dumps({**timing, **meta}, indent=1))
logging.info("timing %s", timing)
logging.info("meta %s", meta)
print(json.dumps({**timing, "effect": effect, "t_e": t_e, "insert_px": int(ins_mask.sum())}))
