"""Round 16 A: reference images of the objects an editor has to redraw (VACE `reference_images`).

From the source video (static camera) the background is the temporal median; at t_e the foreground is what differs
from it. Components that also move later in the clip are the movers; the inserted object is where the editor's input
differs from the source at t_e. Each kept component is cropped (bbox + 20%), scaled to about half the frame height
and centred on a white canvas of the video size. Up to `max_refs` references, largest first, the insertion first.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def _components(mask, min_area):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(stats[i, cv2.CC_STAT_AREA], stats[i, :4]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area], lab


def _card(frame, box, W, H):
    x, y, w, h = box
    px, py = int(0.2 * w) + 2, int(0.2 * h) + 2
    x0, y0, x1, y1 = max(x - px, 0), max(y - py, 0), min(x + w + px, frame.shape[1]), min(y + h + py, frame.shape[0])
    crop = frame[y0:y1, x0:x1]
    s = 0.5 * H / max(crop.shape[0], 1)
    s = min(s, 0.8 * W / max(crop.shape[1], 1))
    crop = cv2.resize(crop, (max(int(crop.shape[1] * s), 1), max(int(crop.shape[0] * s), 1)), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((H, W, 3), 255, np.uint8)
    cy, cx = (H - crop.shape[0]) // 2, (W - crop.shape[1]) // 2
    canvas[cy:cy + crop.shape[0], cx:cx + crop.shape[1]] = crop
    return Image.fromarray(canvas)


def reference_images(source, cond, t_e, max_refs=3, min_area=30):
    """source, cond: T x H x W x 3 uint8 (the editor's resolution). Returns a list of PIL images (may be empty)."""
    T, H, W = source.shape[:3]
    src = source.astype(np.int16)
    bg = np.median(src, axis=0)
    fg = (np.abs(src[t_e] - bg).max(-1) > 25)
    later = (np.abs(np.diff(src[t_e:], axis=0)).max(-1) > 20).any(0) if t_e < T - 1 else np.zeros_like(fg)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    comps, lab = _components(fg, min_area)
    movers = []
    for area, box in comps:
        x, y, w, h = box
        if area < 0.25 * w * h or area > 0.3 * H * W:  # mostly background in its box, or the background itself
            continue
        if later[y:y + h, x:x + w].mean() > 0.05:
            movers.append((area, box))
    ins = (np.abs(cond[t_e].astype(np.int16) - src[t_e]).max(-1) > 25)
    ins_comps, _ = _components(ins, min_area)
    refs = [_card(cond[t_e], b, W, H) for _, b in sorted(ins_comps, key=lambda c: -c[0])[:1]]
    refs += [_card(source[t_e], b, W, H) for _, b in sorted(movers, key=lambda c: -c[0])[: max_refs - len(refs)]]
    return refs
