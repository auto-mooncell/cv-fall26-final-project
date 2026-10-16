"""Metrics and verifier primitives for intervention rollouts.

The functions operate on NumPy arrays and intentionally keep tracking separate
from scoring. A production run can replace :class:`GTMaskTracker` with SAM2 or
CoTracker through the small adapter interface without changing the metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import numpy as np


class Tracker(Protocol):
    def track(self, video: np.ndarray, masks: np.ndarray) -> np.ndarray: ...


@dataclass
class GTMaskTracker:
    """Oracle tracker: returns mask centroids, with NaN for absent objects."""

    def track(self, video: np.ndarray, masks: np.ndarray) -> np.ndarray:
        del video
        return centroid_trajectory(masks)


@dataclass
class ExternalTrackerAdapter:
    """Adapter reserved for SAM2/CoTracker wrappers supplied later."""

    callback: Any

    def track(self, video: np.ndarray, masks: np.ndarray) -> np.ndarray:
        return np.asarray(self.callback(video=video, masks=masks))


def _as_bool_mask(mask: np.ndarray, shape: tuple[int, ...] | None = None) -> np.ndarray:
    value = np.asarray(mask).astype(bool)
    if shape is not None and value.shape != shape:
        raise ValueError(f"mask shape {value.shape} != expected {shape}")
    return value


def centroid_trajectory(mask: np.ndarray) -> np.ndarray:
    """Return `(T, 2)` x/y centroids from a `(T,H,W)` mask."""

    mask = _as_bool_mask(mask)
    if mask.ndim != 3:
        raise ValueError("mask must have shape (T,H,W)")
    out = np.full((mask.shape[0], 2), np.nan, dtype=np.float64)
    yy, xx = np.indices(mask.shape[1:])
    for t, frame in enumerate(mask):
        if frame.any():
            out[t] = [float(xx[frame].mean()), float(yy[frame].mean())]
    return out


def _trajectory_arrays(pred: Any, gt: Any) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if isinstance(gt, Mapping):
        if not isinstance(pred, Mapping):
            raise ValueError("pred and gt trajectories must have matching mapping types")
        keys = sorted(set(gt) & set(pred))
        return [np.asarray(pred[k], dtype=float) for k in keys], [np.asarray(gt[k], dtype=float) for k in keys]
    return [np.asarray(pred, dtype=float)], [np.asarray(gt, dtype=float)]


def trajectory_error(pred: Any, gt: Any) -> float:
    """Mean Euclidean error over finite, time-aligned trajectory points."""

    pred_list, gt_list = _trajectory_arrays(pred, gt)
    errors: list[float] = []
    for p, g in zip(pred_list, gt_list):
        n = min(len(p), len(g))
        if n == 0:
            continue
        delta = p[:n] - g[:n]
        valid = np.isfinite(delta).all(axis=-1)
        if valid.any():
            errors.extend(np.linalg.norm(delta[valid], axis=-1).tolist())
    return float(np.mean(errors)) if errors else float("nan")


def pes_score(pred_error: float, null_error: float) -> float:
    """VideoPhysEdit-style PES: `max(1 - TE_pred / TE_null, -1)`.

    Assumption: `null_error` is the trajectory error of the no-intervention
    rollout against the intervention GT. If the null denominator is zero, a
    perfect prediction receives 1 and any non-perfect prediction receives 0.
    """

    if not np.isfinite(pred_error) or not np.isfinite(null_error):
        return float("nan")
    if null_error <= 1e-12:
        return 1.0 if pred_error <= 1e-12 else 0.0
    return float(max(1.0 - pred_error / null_error, -1.0))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """IoU for a tracked object mask, exposed for Gate 0 reports."""

    return _iou(_as_bool_mask(pred_mask), _as_bool_mask(gt_mask))


def _changed(video: np.ndarray, no_intervention: np.ndarray, threshold: float) -> np.ndarray:
    x, y = np.asarray(video, dtype=float), np.asarray(no_intervention, dtype=float)
    if x.shape != y.shape or x.ndim != 4:
        raise ValueError("videos must have matching (T,H,W,C) shapes")
    return np.max(np.abs(x - y), axis=-1) > threshold


def cf_effect_iou(pred: np.ndarray, gt: np.ndarray, no_intervention: np.ndarray, threshold: float = 1.0) -> float:
    """IoU of pixels that change under the intervention (CF-Effect)."""

    return _iou(_changed(pred, no_intervention, threshold), _changed(gt, no_intervention, threshold))


def cf_preserve_iou(pred: np.ndarray, gt: np.ndarray, no_intervention: np.ndarray, threshold: float = 1.0) -> float:
    """IoU of pixels that remain unchanged under the paired intervention."""

    pred_preserved = ~_changed(pred, no_intervention, threshold)
    gt_preserved = ~_changed(gt, no_intervention, threshold)
    return _iou(pred_preserved, gt_preserved)


def first_contact_time(contact: np.ndarray | None) -> int | None:
    if contact is None:
        return None
    indices = np.flatnonzero(np.asarray(contact, dtype=bool))
    return int(indices[0]) if len(indices) else None


def contact_time_error(pred_contact: np.ndarray | None, gt_contact: np.ndarray | None) -> float:
    p, g = first_contact_time(pred_contact), first_contact_time(gt_contact)
    if p is None and g is None:
        return 0.0
    if p is None or g is None:
        return float("inf")
    return float(abs(p - g))


def unaffected_fidelity(pred: np.ndarray, gt: np.ndarray, unaffected_mask: np.ndarray) -> float:
    """Return 1 - normalized MAE on unaffected pixels (higher is better)."""

    pred, gt = np.asarray(pred, dtype=float), np.asarray(gt, dtype=float)
    mask = _as_bool_mask(unaffected_mask, pred.shape[:3])
    if pred.shape != gt.shape:
        raise ValueError("pred and gt videos must have matching shapes")
    if not mask.any():
        return 1.0
    mae = np.abs(pred - gt)[mask].mean()
    scale = 255.0 if pred.max(initial=1) > 1.5 else 1.0
    return float(max(0.0, 1.0 - mae / scale))


def evaluate_rollout(
    pred_video: np.ndarray,
    gt_intervention_video: np.ndarray,
    gt_no_intervention_video: np.ndarray,
    *,
    pred_trajectory: Any,
    gt_trajectory: Any,
    null_trajectory: Any,
    pred_mask: np.ndarray | None = None,
    gt_mask: np.ndarray | None = None,
    affected_mask: np.ndarray | None = None,
    pred_contact: np.ndarray | None = None,
    gt_contact: np.ndarray | None = None,
    unaffected_mask: np.ndarray | None = None,
    threshold: float = 1.0,
) -> dict[str, float | int | None]:
    """Compute all Gate 0 metrics for one paired rollout."""

    pred_error = trajectory_error(pred_trajectory, gt_trajectory)
    null_error = trajectory_error(null_trajectory, gt_trajectory)
    result: dict[str, float | int | None] = {
        "trajectory_error": pred_error,
        "null_trajectory_error": null_error,
        "pes": pes_score(pred_error, null_error),
        "contact_time_error": contact_time_error(pred_contact, gt_contact),
        "contact_time_pred": first_contact_time(pred_contact),
        "contact_time_gt": first_contact_time(gt_contact),
        "cf_effect_iou": cf_effect_iou(pred_video, gt_intervention_video, gt_no_intervention_video, threshold),
        "cf_preserve_iou": cf_preserve_iou(pred_video, gt_intervention_video, gt_no_intervention_video, threshold),
    }
    if pred_mask is not None and gt_mask is not None:
        result["mask_iou"] = mask_iou(pred_mask, gt_mask)
    if affected_mask is not None:
        # Keep the supplied affected-region contract auditable even when the
        # pixel-difference verifier is used for CF-Effect/CF-Preserve.
        result["affected_pixels"] = int(_as_bool_mask(affected_mask).sum())
    if unaffected_mask is not None:
        result["unaffected_fidelity"] = unaffected_fidelity(pred_video, gt_intervention_video, unaffected_mask)
    return result
