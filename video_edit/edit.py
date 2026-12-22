"""Edit as pixels: edit frame t_e with an image editor and carry the edit to every frame of the clip.

Frames are handled at 960 x 544. For a fixed camera the edited region is pasted in place; under camera motion it is
warped with per-frame homographies estimated from the images (SIFT + RANSAC), falling back to a chained similarity
model when a homography is missing or degenerate."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 960, 544
EDIT_SUFFIX = " Remove the red rectangle. Keep everything else in the image exactly unchanged."


def box_mask(box, scale=1.3, feather=6, w=W, h=H):
    """Feathered mask of the edit box enlarged by `scale` around its centre: (h, w, 1) float in [0, 1]."""
    x0, y0, x1, y1 = box
    cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * scale, (y1 - y0) * scale
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rectangle([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], fill=255)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(feather)), dtype=np.float32)[..., None] / 255.0


def edit_frame(pipe, frame, box, instruction, seed=42, steps=40):
    """Image edit of one frame (960 x 544 RGB uint8). The box is drawn in red on a 1280 x 720 copy and the editor is
    told to act inside it; returns the edited frame at 960 x 544 (float32)."""
    import torch
    big = Image.fromarray(frame).resize((1280, 720), Image.LANCZOS)
    k = 1280 / W
    ImageDraw.Draw(big).rectangle([box[0] * k, box[1] * k, box[2] * k, box[3] * k], outline=(255, 0, 0), width=4)
    out = pipe(prompt=instruction + EDIT_SUFFIX, image=big, num_inference_steps=steps,
               generator=torch.Generator(pipe.device).manual_seed(seed)).images[0]
    return np.asarray(out.convert("RGB").resize((W, H), Image.LANCZOS), dtype=np.float32)


def paste_static(src, edited, mask):
    """Fixed camera: the edited pixels inside the mask go into every frame, the source elsewhere."""
    out = mask[None] * edited[None] + (1 - mask[None]) * src.astype(np.float32)
    return out.round().clip(0, 255).astype(np.uint8)


def changed_pixels(src, edited, threshold=12):
    """(T, h, w) bool: pixels that the edit changed, without isolated specks."""
    diff = (np.abs(src.astype(np.int16) - edited.astype(np.int16)).max(-1) > threshold).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    return np.stack([cv2.morphologyEx(d, cv2.MORPH_OPEN, kernel) > 0 for d in diff])


def homographies(v, t_e=11, ignore=None):
    """H[k] maps frame-t_e pixels to frame-k pixels (SIFT, ratio test, RANSAC). A frame without an estimate keeps the
    previous one; the number of such frames is returned with the maps."""
    sift = cv2.SIFT_create(4000)
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in v]
    msk = None
    if ignore is not None:
        msk = np.full(g[0].shape, 255, np.uint8)
        x0, y0, x1, y1 = [int(round(a)) for a in ignore]
        msk[max(0, y0):y1, max(0, x0):x1] = 0
    kr, dr = sift.detectAndCompute(g[t_e], msk)
    bf = cv2.BFMatcher()
    Hs = np.zeros((len(v), 3, 3))
    fails = 0
    for k in range(len(v)):
        if k == t_e:
            Hs[k] = np.eye(3)
            continue
        kk, dk = sift.detectAndCompute(g[k], None)
        good = [] if dk is None or len(kk) < 2 else [m for m, n in bf.knnMatch(dr, dk, k=2) if m.distance < 0.75 * n.distance]
        h = None
        if len(good) >= 4:
            a = np.float32([kr[m.queryIdx].pt for m in good])
            b = np.float32([kk[m.trainIdx].pt for m in good])
            h, _ = cv2.findHomography(a, b, cv2.RANSAC, 2.0, maxIters=5000, confidence=0.999)
        if h is None:
            fails += 1
        Hs[k] = h if h is not None else (Hs[k - 1] if k > 0 else np.eye(3))
    return Hs, fails


def _similarity(sift, bf, ga, gb, thr=1.5):
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None:
        return None, 0
    good = [m for m, n in bf.knnMatch(da, db, k=2) if m.distance < 0.8 * n.distance]
    if len(good) < 3:
        return None, 0
    a = np.float32([ka[m.queryIdx].pt for m in good])
    b = np.float32([kb[m.trainIdx].pt for m in good])
    w, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=thr, maxIters=5000,
                                         confidence=0.999)
    return (np.vstack([w, [0, 0, 1]]) if w is not None else None), int(inl.sum()) if inl is not None else 0


def similarity_chain(v, t_e=11):
    """Similarity model (rotation, scale, translation) between consecutive frames, composed outward from t_e."""
    sift, bf = cv2.SIFT_create(4000), cv2.BFMatcher()
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in v]
    Hs = np.zeros((len(v), 3, 3))
    Hs[t_e] = np.eye(3)
    for order, step in ((range(t_e + 1, len(v)), -1), (range(t_e - 1, -1, -1), 1)):
        for k in order:
            ref = k + step
            h, n = _similarity(sift, bf, g[ref], g[k])
            Hs[k] = Hs[ref] if (h is None or n < 12) else h @ Hs[ref]
    return Hs


def camera_maps(v, t_e=11):
    """Per-frame maps t_e -> k: homographies, or the chained similarity model when any frame has no estimate or a
    degenerate one (a corner moving more than one frame width)."""
    Hs, fails = homographies(v, t_e)
    h_, w_ = v.shape[1:3]
    c = np.array([[0, 0, 1], [w_, 0, 1], [0, h_, 1], [w_, h_, 1]], float).T
    bad = fails
    for h in Hs:
        q = h @ c
        if not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-6 or np.any(np.abs(q[2]) < 1e-6):
            bad += 1
        elif np.abs(q[:2] / q[2] - c[:2]).max() > w_:
            bad += 1
    return Hs if bad == 0 else similarity_chain(v, t_e)


def warp_paste(src, edited, mask, Hs):
    """Moving camera: frame k = warped mask * warped edit + (1 - warped mask) * source frame k. The mask is replicated
    past the border so an edit touching the frame edge also covers the part the edit frame does not show."""
    h_, w_ = src.shape[1:3]
    out = np.empty_like(src)
    for k in range(len(src)):
        m = cv2.warpPerspective(mask[..., 0], Hs[k], (w_, h_), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)[..., None]
        e = cv2.warpPerspective(edited, Hs[k], (w_, h_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[k] = (m * e.astype(np.float32) + (1 - m) * src[k].astype(np.float32)).round().clip(0, 255).astype(np.uint8)
    return out


def stabilize(v, Hs):
    """Frames warped into frame-t_e coordinates, with masks of the pixels that frame k actually shows."""
    h_, w_ = v.shape[1:3]
    ones = np.ones((h_, w_), np.float32)
    st = np.stack([cv2.warpPerspective(f, np.linalg.inv(h), (w_, h_), borderMode=cv2.BORDER_REPLICATE) for f, h in zip(v, Hs)])
    ok = np.stack([cv2.warpPerspective(ones, np.linalg.inv(h), (w_, h_)) > 0.99 for h in Hs])
    return st, ok
