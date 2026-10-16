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


def _trajectory_summary(pred: Any, gt: Any, *, strict: bool, missing_penalty: float) -> dict[str, float | int | bool]:
    """Compute trajectory error without silently dropping frames or NaNs."""

    pred_list, gt_list = _trajectory_arrays(pred, gt)
    errors: list[float] = []
    missing = 0
    lost = 0
    frames_pred = 0
    frames_gt = 0
    for p, g in zip(pred_list, gt_list):
        frames_pred = max(frames_pred, len(p))
        frames_gt = max(frames_gt, len(g))
        if len(p) != len(g) and strict:
            raise ValueError(f"trajectory frame mismatch: pred={len(p)} gt={len(g)}")
        n = min(len(p), len(g))
        if len(g) > n:
            missing += len(g) - n
            errors.extend([missing_penalty] * (len(g) - n))
        delta = p[:n] - g[:n]
        gt_present = np.isfinite(g[:n]).all(axis=-1)
        pred_present = np.isfinite(p[:n]).all(axis=-1)
        lost += int(np.logical_and(gt_present, ~pred_present).sum())
        valid = np.logical_and(gt_present, pred_present)
        errors.extend(np.linalg.norm(delta[valid], axis=-1).tolist())
        errors.extend([missing_penalty] * int(np.logical_and(gt_present, ~pred_present).sum()))
    total_gt = sum(len(g) for g in gt_list)
    return {
        "error": float(np.mean(errors)) if errors else float("nan"),
        "frames_pred": frames_pred,
        "frames_gt": frames_gt,
        "frame_length_mismatch": frames_pred != frames_gt,
        "missing_frames": missing,
        "lost_frames": lost,
        "lost_rate": float((missing + lost) / total_gt) if total_gt else 0.0,
    }


def trajectory_error(pred: Any, gt: Any, *, strict: bool = True, missing_penalty: float = 1.0) -> float:
    """Mean trajectory error; strict mode raises instead of truncating."""

    return float(_trajectory_summary(pred, gt, strict=strict, missing_penalty=missing_penalty)["error"])


def pes_score(pred_error: float, null_error: float) -> float:
    """VideoPhysEdit PES: ``max(1 - TE_pred / TE_null, -1)``.

    The paper sums TE over scored objects *before* taking this ratio.  This
    scalar helper is kept for callers that already performed that aggregation.
    A zero null denominator is treated as a no-op case: a perfect prediction
    gets one and any non-perfect prediction gets zero.
    """

    if not np.isfinite(pred_error) or not np.isfinite(null_error):
        return float("nan")
    if null_error <= 1e-12:
        return 1.0 if pred_error <= 1e-12 else 0.0
    return float(max(1.0 - pred_error / null_error, -1.0))


def _pad_trajectory(value: np.ndarray, length: int) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    if value.ndim != 2 or value.shape[1] != 2:
        raise ValueError("trajectories must have shape (T,2)")
    if len(value) >= length:
        return value[:length]
    padded = np.full((length, 2), np.nan, dtype=float)
    padded[:len(value)] = value
    return padded


def _vpe_te(pred: np.ndarray, ref: np.ndarray, *, missing_penalty: float = 1.0) -> float:
    """Trajectory Error used by VideoPhysEdit's PES.

    The published definition aligns each object at the first jointly tracked
    frame and scores displacement relative to that frame.  The paper uses the
    distance to the nearest image edge for a missing track; this implementation
    receives no image geometry, so ``missing_penalty`` is an explicit bounded
    proxy (one pixel by default).  Frames where the reference object is absent
    are ineligible and are omitted.
    """

    length = max(len(pred), len(ref))
    p, r = _pad_trajectory(pred, length), _pad_trajectory(ref, length)
    ref_valid = np.isfinite(r).all(axis=-1)
    pred_valid = np.isfinite(p).all(axis=-1)
    eligible = np.flatnonzero(ref_valid)
    if not len(eligible):
        return float("nan")
    jointly_tracked = np.flatnonzero(ref_valid & pred_valid)
    if len(jointly_tracked) >= 3:
        anchor = int(jointly_tracked[0])
        errors = []
        for t in eligible:
            if pred_valid[t]:
                errors.append(float(np.linalg.norm((p[t] - p[anchor]) - (r[t] - r[anchor]))))
            else:
                errors.append(float(missing_penalty))
        return float(np.mean(errors))
    # Appendix B declares TE unavailable with fewer than three jointly tracked
    # frames unless missing-track penalties are present.  For a missing track,
    # retain the bounded penalty so aggregate PES remains well-defined.
    missing = np.logical_and(ref_valid, ~pred_valid)
    if missing.any():
        return float(missing_penalty)
    return float("nan")


def _trajectory_triplets(pred: Any, ref: Any, null: Any) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if isinstance(ref, Mapping):
        if not isinstance(pred, Mapping) or not isinstance(null, Mapping):
            raise ValueError("pred, ref and null trajectories must have matching mapping types")
        keys = sorted(set(ref) & set(pred) & set(null))
        return [(np.asarray(pred[k], dtype=float), np.asarray(ref[k], dtype=float),
                 np.asarray(null[k], dtype=float)) for k in keys]
    return [(np.asarray(pred, dtype=float), np.asarray(ref, dtype=float), np.asarray(null, dtype=float))]


def _vpe_pes_aggregate(pred: Any, ref: Any, null: Any) -> tuple[float, float, int]:
    """Return summed TE_pred, summed TE_null, and number of scored objects."""

    pred_sum = null_sum = 0.0
    scored = 0
    for p, r, n in _trajectory_triplets(pred, ref, null):
        te_pred = _vpe_te(p, r)
        te_null = _vpe_te(n, r)
        # VideoPhysEdit excludes changes below max(0.05*r_pix, 1 pixel).
        # No projected radius is available here, so the documented 1-pixel
        # floor is the conservative applicable threshold.
        if np.isfinite(te_null) and te_null >= 1.0 and np.isfinite(te_pred):
            pred_sum += te_pred
            null_sum += te_null
            scored += 1
    return pred_sum, null_sum, scored


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """IoU for a tracked object mask, exposed for Gate 0 reports."""

    return _iou(_as_bool_mask(pred_mask), _as_bool_mask(gt_mask))


def _normalized_video(video: np.ndarray) -> np.ndarray:
    raw = np.asarray(video)
    value = raw.astype(np.float32)
    if value.ndim != 4:
        raise ValueError("video must have shape (T,H,W,C)")
    if np.issubdtype(raw.dtype, np.integer):
        return value / 255.0
    if value.size and (value.min() < 0.0 or value.max() > 1.0):
        raise ValueError("floating-point videos must already use normalized [0,1] values")
    return value


def _validate_change_threshold(change_threshold: float) -> float:
    if not 0.0 < change_threshold <= 0.5:
        raise ValueError("change_threshold must be in (0, 0.5] on normalized [0,1] scale")
    return float(change_threshold)


def _box_blur(video: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return video.astype(np.float32, copy=False)
    padded = np.pad(video, ((0, 0), (radius, radius), (radius, radius), (0, 0)), mode="edge")
    result = np.zeros_like(video, dtype=np.float32)
    count = (2 * radius + 1) ** 2
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            result += padded[:, dy:dy + video.shape[1], dx:dx + video.shape[2]]
    return result / count


def robust_change(video_a: np.ndarray, video_b: np.ndarray, change_threshold: float = 0.04,
                  min_neighbors: int = 2) -> np.ndarray:
    """Robust change map for generated paired videos.

    Videos are normalized, box-blurred before comparison, and cleaned by a
    3x3 temporal-frame-wise majority filter. The default threshold is about
    10/255, deliberately above small codec/noise fluctuations.
    """

    x, y = _normalized_video(video_a), _normalized_video(video_b)
    if x.shape != y.shape:
        raise ValueError("paired videos must have matching shapes")
    distance = np.sqrt(np.mean((_box_blur(x) - _box_blur(y)) ** 2, axis=-1))
    raw = distance > _validate_change_threshold(change_threshold)
    padded = np.pad(raw, ((0, 0), (1, 1), (1, 1)), mode="constant")
    neighbors = sum(padded[:, dy:dy + raw.shape[1], dx:dx + raw.shape[2]]
                    for dy in range(3) for dx in range(3))
    return neighbors >= min_neighbors


def _changed(video: np.ndarray, no_intervention: np.ndarray, change_threshold: float = 0.04) -> np.ndarray:
    """Compatibility alias; use robust_change for generated video pairs."""

    x, y = np.asarray(video, dtype=float), np.asarray(no_intervention, dtype=float)
    if x.shape != y.shape or x.ndim != 4:
        raise ValueError("videos must have matching (T,H,W,C) shapes")
    return robust_change(x, y, change_threshold=change_threshold)


def _effect_iou(pred_change: np.ndarray, gt_change: np.ndarray) -> float:
    """IoU with causal effect semantics for empty sets."""

    pred_any, gt_any = bool(np.asarray(pred_change).any()), bool(np.asarray(gt_change).any())
    if not gt_any:
        return 1.0 if not pred_any else 0.0
    if not pred_any:
        return 0.0
    return _iou(pred_change, gt_change)


def cf_effect_iou(pred: np.ndarray, gt: np.ndarray, no_intervention: np.ndarray,
                  change_threshold: float = 0.04) -> float:
    """Deprecated pixel-reference alias; prefer paired_cf_effect_iou."""

    return paired_cf_effect_iou(pred, no_intervention, gt, no_intervention,
                                change_threshold=change_threshold)


def cf_preserve_iou(pred: np.ndarray, gt: np.ndarray, no_intervention: np.ndarray,
                    change_threshold: float = 0.04) -> float:
    """Deprecated pixel-reference alias; prefer paired_cf_preserve_iou."""

    return paired_cf_preserve_iou(pred, no_intervention, gt, no_intervention,
                                  change_threshold=change_threshold)


def region_cf_effect_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, no_mask: np.ndarray,
                         pred_no_mask: np.ndarray | None = None) -> float:
    """Object/region CF-Effect using tracked masks (Gate 0 definition).

    Assumption: when only one generated rollout is available, `no_mask` is the
    paired no-intervention GT/object track. With a model-generated paired
    rollout, pass its no-intervention mask instead.
    """

    pred_reference = pred_no_mask if pred_no_mask is not None else no_mask
    pred_change = np.logical_xor(_as_bool_mask(pred_mask), _as_bool_mask(pred_reference))
    gt_change = np.logical_xor(_as_bool_mask(gt_mask), _as_bool_mask(no_mask))
    return _effect_iou(pred_change, gt_change)


def region_cf_preserve_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, no_mask: np.ndarray,
                           pred_no_mask: np.ndarray | None = None) -> float:
    pred_reference = pred_no_mask if pred_no_mask is not None else no_mask
    pred_change = np.logical_xor(_as_bool_mask(pred_mask), _as_bool_mask(pred_reference))
    gt_change = np.logical_xor(_as_bool_mask(gt_mask), _as_bool_mask(no_mask))
    return _iou(~pred_change, ~gt_change)


def paired_cf_effect_iou(pred_intervention: np.ndarray, pred_no_intervention: np.ndarray,
                         gt_intervention: np.ndarray, gt_no_intervention: np.ndarray,
                         *, change_threshold: float = 0.04) -> float:
    """CF-Effect from model's same-seed intervention/no-intervention pair."""

    pred_change = robust_change(pred_intervention, pred_no_intervention, change_threshold)
    gt_change = robust_change(gt_intervention, gt_no_intervention, change_threshold)
    return _effect_iou(pred_change, gt_change)


def paired_cf_preserve_iou(pred_intervention: np.ndarray, pred_no_intervention: np.ndarray,
                           gt_intervention: np.ndarray, gt_no_intervention: np.ndarray,
                           *, change_threshold: float = 0.04) -> float:
    pred_change = robust_change(pred_intervention, pred_no_intervention, change_threshold)
    gt_change = robust_change(gt_intervention, gt_no_intervention, change_threshold)
    return _iou(~pred_change, ~gt_change)


def first_contact_time(contact: np.ndarray | None) -> int | None:
    if contact is None:
        return None
    indices = np.flatnonzero(np.asarray(contact, dtype=bool))
    return int(indices[0]) if len(indices) else None


def contact_time_error(pred_contact: np.ndarray | None, gt_contact: np.ndarray | None,
                       *, horizon: int | None = None) -> float:
    p, g = first_contact_time(pred_contact), first_contact_time(gt_contact)
    if p is None and g is None:
        return 0.0
    if p is None or g is None:
        if horizon is None:
            horizon = max(len(pred_contact) if pred_contact is not None else 0,
                          len(gt_contact) if gt_contact is not None else 0, 1)
        return float(horizon)
    return float(abs(p - g))


def contact_missed(pred_contact: np.ndarray | None, gt_contact: np.ndarray | None) -> bool:
    p, g = first_contact_time(pred_contact), first_contact_time(gt_contact)
    return (p is None) != (g is None)


def unaffected_fidelity(pred: np.ndarray, gt: np.ndarray, unaffected_mask: np.ndarray) -> float:
    """Return 1 - normalized MAE on unaffected pixels (higher is better)."""

    pred_raw, gt_raw = np.asarray(pred), np.asarray(gt)
    scale = 255.0 if np.issubdtype(pred_raw.dtype, np.integer) else 1.0
    pred, gt = pred_raw.astype(float), gt_raw.astype(float)
    mask = _as_bool_mask(unaffected_mask, pred.shape[:3])
    if pred.shape != gt.shape:
        raise ValueError("pred and gt videos must have matching shapes")
    if not mask.any():
        return 1.0
    mae = np.abs(pred - gt)[mask].mean()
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
    gt_no_mask: np.ndarray | None = None,
    pred_no_mask: np.ndarray | None = None,
    pred_no_intervention_video: np.ndarray | None = None,
    affected_mask: np.ndarray | None = None,
    pred_contact: np.ndarray | None = None,
    gt_contact: np.ndarray | None = None,
    unaffected_mask: np.ndarray | None = None,
    change_threshold: float = 0.04,
) -> dict[str, Any]:
    """Compute Gate 0 region metrics and optional paired-video metrics.

    Region metrics are preferred for Gate 0. Paired metrics are preferred for
    future verifier/RL use because the model's own same-seed rendering bias is
    shared by both rollouts.
    """

    _validate_change_threshold(change_threshold)
    pred_summary = _trajectory_summary(pred_trajectory, gt_trajectory, strict=False, missing_penalty=1.0)
    null_summary = _trajectory_summary(null_trajectory, gt_trajectory, strict=False, missing_penalty=1.0)
    pred_error = float(pred_summary["error"])
    null_error = float(null_summary["error"])
    pes_pred_error, pes_null_error, pes_objects = _vpe_pes_aggregate(
        pred_trajectory, gt_trajectory, null_trajectory
    )
    horizon = int(pred_video.shape[0])
    result: dict[str, float | int | None] = {
        "trajectory_error": pred_error,
        "null_trajectory_error": null_error,
        "pes": pes_score(pes_pred_error, pes_null_error) if pes_objects else float("nan"),
        "pes_trajectory_error": pes_pred_error,
        "pes_null_trajectory_error": pes_null_error,
        "pes_objects_scored": pes_objects,
        "pes_unavailable": pes_objects == 0,
        "frames_pred": int(pred_summary["frames_pred"]),
        "frames_gt": int(pred_summary["frames_gt"]),
        "frame_length_mismatch": bool(pred_summary["frame_length_mismatch"]),
        "trajectory_missing_frames": int(pred_summary["missing_frames"]),
        "trajectory_lost_frames": int(pred_summary["lost_frames"]),
        "trajectory_lost_rate": float(pred_summary["lost_rate"]),
        "contact_time_error": contact_time_error(pred_contact, gt_contact, horizon=horizon),
        "contact_missed": contact_missed(pred_contact, gt_contact),
        "contact_time_pred": first_contact_time(pred_contact),
        "contact_time_gt": first_contact_time(gt_contact),
    }
    if pred_mask is not None and gt_mask is not None:
        result["mask_iou"] = mask_iou(pred_mask, gt_mask)
        if gt_no_mask is not None:
            result["region_cf_effect_iou"] = region_cf_effect_iou(pred_mask, gt_mask, gt_no_mask, pred_no_mask)
            result["region_cf_preserve_iou"] = region_cf_preserve_iou(pred_mask, gt_mask, gt_no_mask, pred_no_mask)
    if pred_no_intervention_video is not None:
        gt_change = robust_change(gt_intervention_video, gt_no_intervention_video, change_threshold)
        result["paired_cf_effect_iou"] = paired_cf_effect_iou(
            pred_video, pred_no_intervention_video, gt_intervention_video, gt_no_intervention_video,
            change_threshold=change_threshold)
        result["paired_cf_preserve_iou"] = paired_cf_preserve_iou(
            pred_video, pred_no_intervention_video, gt_intervention_video, gt_no_intervention_video,
            change_threshold=change_threshold)
        result["gt_change_empty"] = not bool(gt_change.any())
    elif gt_mask is not None and gt_no_mask is not None:
        gt_change = np.logical_xor(_as_bool_mask(gt_mask), _as_bool_mask(gt_no_mask))
        result["gt_change_empty"] = not bool(gt_change.any())
    if affected_mask is not None:
        # Keep the supplied affected-region contract auditable even when the
        # pixel-difference verifier is used for CF-Effect/CF-Preserve.
        result["affected_pixels"] = int(_as_bool_mask(affected_mask).sum())
    if unaffected_mask is not None:
        result["unaffected_fidelity"] = unaffected_fidelity(pred_video, gt_intervention_video, unaffected_mask)
    return result
