"""CPU smoke generator for paired physical intervention rollouts.

This module has no fallback fake renderer: if pybullet is unavailable it exits
with a clear message and produces no data. The renderer is deliberately simple
top-down RGB so that the pair/metadata contract can be tested cheaply.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


try:  # optional dependency; importing this module must remain possible
    import pybullet as p
    import pybullet_data
except ImportError:  # pragma: no cover - exercised by the environment audit
    p = None
    pybullet_data = None


WIDTH, HEIGHT, FRAMES = 64, 64, 32


def _draw_disk(frame: np.ndarray, x: float, y: float, radius: int, color: tuple[int, int, int]) -> np.ndarray:
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    frame[disk] = color
    return disk


def _render(ball: np.ndarray, barrier: bool) -> tuple[np.ndarray, np.ndarray]:
    video = np.zeros((FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    masks = np.zeros((FRAMES, HEIGHT, WIDTH), dtype=np.uint8)
    for t, pos in enumerate(ball):
        frame = np.full((HEIGHT, WIDTH, 3), (35, 42, 48), dtype=np.uint8)
        if barrier:
            frame[18:48, 33:36] = (190, 150, 45)
        masks[t] = _draw_disk(frame, 12 + pos[0] * 16, 32 - pos[1] * 16, 4, (60, 170, 230))
        video[t] = frame
    return video, masks


def _rollout(intervened: bool, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if p is None:
        raise RuntimeError("pybullet is not installed; refusing to fabricate smoke output")
    rng = np.random.default_rng(seed)
    client = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(0, -9.81, 0)
        p.loadURDF("plane.urdf")
        ball_shape = p.createCollisionShape(p.GEOM_SPHERE, radius=0.12)
        ball_id = p.createMultiBody(0.2, ball_shape, -1, [0.0, 0.35, 0.0])
        p.changeDynamics(ball_id, -1, restitution=0.15, lateralFriction=0.4)
        barrier_id = None
        if intervened:
            barrier_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.08, 0.5, 0.3])
            # Keep the smoke horizon short but make the intervention causal:
            # the moving sphere reaches this blocker within a few steps.
            barrier_id = p.createMultiBody(0.0, barrier_shape, -1, [0.08, 0.5, 0.0])
        positions: list[list[float]] = []
        contacts: list[bool] = []
        for _ in range(FRAMES):
            if not positions:
                p.applyExternalForce(ball_id, -1, [20.0 + rng.normal(0, 0.2), 0, 0], [0, 0, 0], p.WORLD_FRAME)
            p.stepSimulation()
            pos, _ = p.getBasePositionAndOrientation(ball_id)
            positions.append([float(pos[0]), float(pos[1])])
            contacts.append(bool(barrier_id is not None and p.getContactPoints(bodyA=ball_id, bodyB=barrier_id)))
        trajectory = np.asarray(positions, dtype=np.float32)
        video, mask = _render(trajectory, intervened)
        return video, mask, trajectory, np.asarray(contacts, dtype=np.uint8)
    finally:
        p.disconnect(client)


def generate_pairs(output: Path, pairs: int = 1, seed: int = 0) -> list[dict[str, Any]]:
    if p is None:
        raise RuntimeError("pybullet is unavailable; install it outside this sandbox before running")
    if not 1 <= pairs <= 20:
        raise ValueError("smoke generator accepts 1..20 pairs")
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for index in range(pairs):
        current_seed = seed + index
        no_video, no_mask, no_traj, no_contact = _rollout(False, current_seed)
        yes_video, yes_mask, yes_traj, yes_contact = _rollout(True, current_seed)
        stem = output / f"pair_{index:04d}"
        np.savez_compressed(
            stem.with_suffix(".npz"),
            no_intervention_video=no_video,
            intervention_video=yes_video,
            no_intervention_mask=no_mask,
            intervention_mask=yes_mask,
            no_intervention_trajectory=no_traj,
            intervention_trajectory=yes_traj,
            no_intervention_contact=no_contact,
            intervention_contact=yes_contact,
        )
        record = {
            "pair_id": index,
            "seed": current_seed,
            "intervention": {
                "type": "geometry_insert",
                "shape": "barrier",
                "position": [1.25, 0.5, 0.0],
                "frame": 0,
                "mass_kg": 0.0,
            },
            "artifact": str(stem.with_suffix(".npz")),
        }
        stem.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
    (output / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/smoke"))
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if p is None:
        print("pybullet unavailable; no output generated")
        return 2
    records = generate_pairs(args.output, args.pairs, args.seed)
    print(f"generated {len(records)} paired rollouts in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
