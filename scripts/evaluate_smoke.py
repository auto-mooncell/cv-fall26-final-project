"""Run oracle metric checks over the small PyBullet paired-rollout corpus."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import centroid_trajectory, evaluate_rollout


def score_pair(path: Path) -> dict[str, dict[str, float | bool]]:
    data = np.load(path)
    yes = data["intervention_video"]
    no = data["no_intervention_video"]
    yes_mask = data["intervention_mask"]
    no_mask = data["no_intervention_mask"]
    # PES is defined in projected pixel coordinates.  The generator also
    # stores world-space 2-D states for physics inspection; derive pixel
    # centroids for the metric rather than mixing units with the one-pixel PES
    # threshold.
    yes_traj = centroid_trajectory(yes_mask)
    no_traj = centroid_trajectory(no_mask)
    yes_contact = data["intervention_contact"]
    no_contact = data["no_intervention_contact"]
    common = dict(
        gt_intervention_video=yes,
        gt_no_intervention_video=no,
        gt_trajectory=yes_traj,
        null_trajectory=no_traj,
        gt_mask=yes_mask,
        gt_no_mask=no_mask,
        gt_contact=yes_contact,
        pred_no_intervention_video=no,
        unaffected_mask=np.ones(yes.shape[:3], dtype=bool),
    )
    oracle = evaluate_rollout(
        yes, pred_trajectory=yes_traj, pred_mask=yes_mask,
        pred_contact=yes_contact, **common,
    )
    source_copy = evaluate_rollout(
        no, pred_trajectory=no_traj, pred_mask=no_mask,
        pred_contact=no_contact, **common,
    )
    fields = ("pes", "paired_cf_effect_iou", "paired_cf_preserve_iou", "region_cf_effect_iou",
              "region_cf_preserve_iou", "trajectory_error", "contact_time_error")
    return {
        "oracle_gt_to_gt": {k: oracle.get(k) for k in fields},
        "source_copy": {k: source_copy.get(k) for k in fields},
    }


def mean_records(records: list[dict[str, dict[str, float | bool]]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for method in ("oracle_gt_to_gt", "source_copy"):
        out[method] = {}
        for key in records[0][method]:
            vals = [float(r[method][key]) for r in records if r[method][key] is not None]
            out[method][key] = float(np.mean(vals))
    return out


def main() -> int:
    root = Path("data/smoke")
    files = sorted(root.glob("pair_*.npz"))
    if not files:
        raise SystemExit("no smoke pairs found")
    records = [score_pair(path) for path in files]
    summary = {"pairs": len(files), "mean": mean_records(records), "first_pair": records[0]}
    Path("runs/smoke_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["mean"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
