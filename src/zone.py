"""Dynamic-zone mask: where an insertion can plausibly have consequences, computed from inputs only.

zone = dilate( union_t |source[t] - source[t-1]| > thr   (paths of everything that moves in the source)
               OR |cond[t_e] - source[t_e]| > thr )       (the pasted object)
The VACE mask is `zone` for frames >= t_e and 0 before, so the editor regenerates inside the zone and
copies the source everywhere else through the inactive stream. No ground truth is used.
`coverage` reports how much of the true consequence (target vs cond, frames >= t_e) falls inside it.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

# round 20 E7: zone dilation as a fraction of the width; ZONE_DILATE widens it for training, generation and pair filtering
DILATE = float(os.environ.get("ZONE_DILATE", "0.06"))


def zone_mask(source: np.ndarray, cond: np.ndarray, t_e: int, thr: int = 20, dilate_frac: float | None = None) -> np.ndarray:
    """source, cond: T x H x W x 3 uint8 -> T x H x W bool mask (False before t_e)."""
    src = source.astype(np.int16)
    moving = (np.abs(np.diff(src, axis=0)).max(-1) > thr).any(0)
    pasted = np.abs(cond[t_e].astype(np.int16) - src[t_e]).max(-1) > thr
    zone = (moving | pasted).astype(np.uint8)
    zone = cv2.morphologyEx(zone, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop codec/render speckle
    dilate_frac = DILATE if dilate_frac is None else dilate_frac
    k = max(3, int(round(dilate_frac * source.shape[2])) | 1)
    zone = cv2.dilate(zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    mask = np.zeros(source.shape[:3], bool)
    mask[t_e:] = zone
    return mask


def coverage(mask: np.ndarray, cond: np.ndarray, target: np.ndarray, t_e: int, thr: int = 30) -> dict:
    """Fraction of true consequence pixels (|target - cond| > thr after t_e) inside the mask, and zone area."""
    changed = np.abs(target[t_e:].astype(np.int16) - cond[t_e:].astype(np.int16)).max(-1) > thr
    inside = (changed & mask[t_e:]).sum()
    return {"coverage": float(inside / max(changed.sum(), 1)), "changed_px": int(changed.sum()),
            "zone_area_frac": float(mask[t_e:].mean()) if mask[t_e:].size else 0.0}


def composite(gen: np.ndarray, base: np.ndarray, mask: np.ndarray, feather: int = 7) -> np.ndarray:
    """Copy `base` outside the zone, keep `gen` inside; mask is resized to gen's resolution and feathered
    (Gaussian, `feather` px) so there is no seam. gen, base: T x H x W x 3 uint8; mask: T x h x w bool."""
    T, H, W = gen.shape[:3]
    out = np.empty_like(gen)
    for t in range(T):
        m = mask[t].astype(np.float32)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
        if not m.any():
            out[t] = base[t]
            continue
        k = 2 * feather + 1
        m = cv2.GaussianBlur(m, (k, k), 0)[..., None]
        out[t] = np.clip(gen[t] * m + base[t] * (1 - m) + 0.5, 0, 255).astype(np.uint8)
    return out
