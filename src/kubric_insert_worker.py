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


statics = [add_object([(0.0, -1.2, 0.2), (1.6, 1.2, 0.8)], (0.6, 1.1)) for _ in range(rng.randint(1, 3))]
dynamics = [add_object([(-3.2, -1.2, 0.2), (-2.0, 1.2, 0.8)], (0.5, 0.9)) for _ in range(rng.randint(1, 3))]
simulator.run(frame_start=-40, frame_end=0)  # let everything settle on the floor
for o in statics + dynamics:
    o.velocity, o.angular_velocity = (0., 0., 0.), (0., 0., 0.)
for o in dynamics:
    target = np.array(rng.choice(statics).position)[:2] + rng.normal(0, 0.4, 2)
    d = target - np.array(o.position)[:2]
    o.velocity = tuple(np.r_[d / np.linalg.norm(d) * rng.uniform(3.5, 5.5), 0.0])
init = {o: (o.position, o.quaternion, o.velocity, o.angular_velocity) for o in statics + dynamics}
T = FLAGS.frame_end
tic["scene"] = time.time()


PARK = (60.0, 60.0, -30.0)  # far outside the dome and the view: a parked object cannot touch or be seen


def simulate(ins=None, at=None):
    """Reset every object to its initial state (the inserted object, if any, to `at`, or parked), simulate frames
    1..T; positions (T, n, 3) of the original objects. The container's Kubric cannot re-add a removed object, so the
    source is simulated with the inserted object parked instead of removed."""
    for o, (p, q, v, w) in init.items():
        o.position, o.quaternion, o.velocity, o.angular_velocity = p, q, v, w
    if ins is not None:
        ins.position, ins.quaternion = (at if at is not None else PARK), (1.0, 0.0, 0.0, 0.0)
        ins.velocity, ins.angular_velocity = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    simulator.run(frame_start=1, frame_end=T)
    return np.array([[o.get_value_at("position", f) for o in statics + dynamics] for f in range(1, T + 1)])


# Search the insertion with physics only: frames up to t_e must be identical to the source (the new object must not
# touch anything before it appears) and some original object must move >= min_effect away from its source path.
src_traj = simulate()
for attempt in range(25):
    t_e = 0 if rng.rand() < 0.4 else int(rng.randint(4, 17))
    a = len(statics) + int(rng.randint(len(dynamics)))
    t_c = int(rng.randint(min(t_e + 6, T - 12), T - 10))
    x, y, _ = src_traj[t_c, a]
    ins = gso.create(asset_id=rng.choice(train_obj))
    s = rng.uniform(0.5, 0.9)
    ins.scale = s / np.max(ins.bounds[1] - ins.bounds[0])
    at = (x + rng.normal(0, 0.08), y + rng.normal(0, 0.08), (ins.bounds[1][2] - ins.bounds[0][2]) / 2 + 0.01)
    ins.position = at
    ins.friction, ins.restitution, ins.mass = 0.4, 0.3, float(rng.uniform(1.0, 4.0))
    scene.add(ins)
    tgt_traj = simulate(ins, at)
    pre = float(np.abs(tgt_traj[: t_e + 1] - src_traj[: t_e + 1]).max())
    effect = float(np.linalg.norm(tgt_traj - src_traj, axis=-1)[t_e:].max())
    if pre < 1e-3 and effect >= FLAGS.min_effect:
        break
    scene.remove(ins)
else:
    raise SystemExit("no valid insertion in 25 attempts")
tic["search"] = time.time()

src_traj = simulate(ins)  # source keyframes, inserted object parked (the rendered trajectories are the ones saved)
src = renderer.render(return_layers=("rgba", "segmentation"))
tic["render_source"] = time.time()
tgt_traj = simulate(ins, at)  # counterfactual keyframes
pre = float(np.abs(tgt_traj[: t_e + 1] - src_traj[: t_e + 1]).max())
effect = float(np.linalg.norm(tgt_traj - src_traj, axis=-1)[t_e:].max())
if pre >= 1e-3 or effect < FLAGS.min_effect:
    raise SystemExit(f"re-simulation diverged: pre {pre:.4f}, effect {effect:.3f}")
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
meta = {"hdri": hdri_id, "statics": [o.asset_id for o in statics], "dynamics": [o.asset_id for o in dynamics],
        "insertion": ins.asset_id, "t_e": t_e, "t_c": t_c, "effect": effect, "insert_px": int(ins_mask.sum()),
        "search_attempts": attempt + 1, "pre_insertion_max_dev": pre,
        "spp": FLAGS.spp, "resolution": FLAGS.resolution, "frames": T, "fps": FLAGS.frame_rate}
np.savez_compressed(output_dir / "pair.npz", source=source, target=target, cond=cond, t_e=np.int32(t_e),
                    insert_mask=ins_mask, src_traj=src_traj, tgt_traj=tgt_traj,
                    meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
keys = list(tic)
timing = {k: round(tic[k] - tic[keys[i - 1]], 1) for i, k in enumerate(keys) if i}
timing["total"] = round(time.time() - tic["start"], 1)
timing["frames_rendered"] = T + (T - t_e)
(output_dir / "timing.json").write_text(json.dumps({**timing, **meta}, indent=1))
logging.info("timing %s", timing)
logging.info("meta %s", meta)
print(json.dumps({**timing, "effect": effect, "t_e": t_e, "insert_px": int(ins_mask.sum())}))
