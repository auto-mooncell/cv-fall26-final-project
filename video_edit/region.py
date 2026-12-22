"""The region R that an edit can affect (Sec. 3.1 and Supp. A).

R is computed in frame-t_e coordinates: pixels whose two-frame difference exceeds 25 from the edit frame on, in
connected components of at least 60 px, united over time, plus the edit box, dilated and mapped back to every frame.
If this covers more than 60 % of the frame (exposure drift, handheld parallax), R is instead the tracks of the mover and
of the edited object plus the edit box. Frames before t_e are outside R (they are pinned).

Returns a (T, 360, 640) bool array, True = inside R (generated), the grid the renderer expects."""
import cv2
import numpy as np
from scipy import ndimage

from .edit import stabilize

OUT_W, OUT_H = 640, 360


def _to_frames(mask, T, t_e, Hs=None):
    """frame-t_e mask (h, w) -> (T, 360, 640), empty before t_e; warped by Hs[k] if the camera moves."""
    z = np.zeros((T, OUT_H, OUT_W), bool)
    h_, w_ = mask.shape
    for k in range(t_e, T):
        m = mask if Hs is None else cv2.warpPerspective(mask, Hs[k], (w_, h_), flags=cv2.INTER_NEAREST)
        z[k] = cv2.resize(m, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST) > 0
    return z


def affected_region(src, t_e, box, Hs=None, track_masks=None, diff_thr=25, min_px=60, max_frac=0.6, dil=25, dil_tracks=41):
    """src: (T, 544, 960, 3) uint8 source clip; box: edit box (x0, y0, x1, y1) in frame t_e; Hs: per-frame maps
    t_e -> k for a moving camera (None for a fixed camera); track_masks: optional list of (T, h, w) bool masks of the
    mover and the edited object, used when the motion region covers too much of the frame."""
    T, h_, w_ = src.shape[:3]
    if Hs is None:
        v, ok = src, np.ones((T, h_, w_), bool)
    else:
        v, ok = stabilize(src, Hs)          # frame-t_e coordinates; ok marks the pixels frame k actually shows
    f = v.astype(np.float32)
    U = np.zeros((h_, w_), bool)
    for k in range(max(t_e, 2), T):
        mv = (np.abs(f[k] - f[k - 2]).mean(-1) > diff_thr) & ok[k] & ok[k - 2]
        lab, n = ndimage.label(mv)
        if n:
            sz = ndimage.sum(mv, lab, range(1, n + 1))
            U |= np.isin(lab, 1 + np.nonzero(sz >= min_px)[0])
    E = np.zeros((h_, w_), bool)
    x0, y0, x1, y1 = [int(round(a)) for a in box]
    E[max(0, y0):y1, max(0, x0):x1] = True
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil, dil))
    z = _to_frames(cv2.dilate((U | E).astype(np.uint8), ker), T, t_e, Hs)
    if z[t_e:].mean() <= max_frac or not track_masks:
        return z
    # fallback: union of the tracks from t_e on, in frame-t_e coordinates (stabilised for a moving camera), plus the
    # edit box, dilated and mapped back to every frame like the motion region
    Ut = np.zeros((h_, w_), bool)
    for mk in track_masks:
        for k in range(t_e, min(T, len(mk))):
            m = cv2.resize(mk[k].astype(np.uint8), (w_, h_), interpolation=cv2.INTER_NEAREST)
            if Hs is not None:
                m = cv2.warpPerspective(m, np.linalg.inv(Hs[k]), (w_, h_), flags=cv2.INTER_NEAREST)
            Ut |= m > 0
    ker_tracks = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_tracks, dil_tracks))
    return _to_frames(cv2.dilate((Ut | E).astype(np.uint8), ker_tracks), T, t_e, Hs)
