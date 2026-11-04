"""Comparison page (every video 5 x 6 with every method): editor inputs for the 12 round-24 edits that
have no round-25 grid (no manifest intervention / tracks, so no physics or D4g column), and an H3 f3 prompt per pair.
Window = 96 frames at 24 fps from t24 - 8 (t_e = 8, as the other sets), 960x544. none.mp4 = the source with the
Qwen-Image-2.1 edit from t_e on:
  add / static delete / static replace -> the edited pixels (|edit - frame t| > 18 near the region, hull, feathered,
      as r25_prep.patch) composited onto every frame >= t_e (the "inserted, no reaction" input of rounds 20-25)
  moving delete / replace (the target moves > 15 px over the next 10 frames) -> the target is followed (components of
      |frame - median plate| > 35, nearest centroid) and filled from the plate; a replacing object (the edited pixels
      at t) is moved along the target's path (no reaction = source motion)
prompt.txt = neutral scene text without trajectories + the inserted object as "a real, rigid object" (25d f3 feeding).
Also writes prompt.txt into the round-25 section-0 input dirs (runs/r25/inputs, inputs2) so H3 f3 can run there too.
Usage: python (cv2, av, scipy) r25_r24_inputs.py"""
import json
from pathlib import Path

try:
    import av
except ImportError:
    av = None
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

R = Path("/path/to/project")
OUT = R / "runs/r25/inputs_r24"
W, H, T, TE = 960, 544, 96, 8
BOX = "A small brown cardboard box stands on the table; it is a real, rigid object."
BLOCK = "A small brown wooden block stands on the billiard cloth; it is a real, rigid object."
CAROM = ("A fixed camera films a carom billiards match in a sports hall from above and behind. Balls roll on the blue "
         "table; players and spectators stand around.")
DUCKS = "A fixed camera films a light wooden coffee table indoors in front of a yellow sofa."
DOM = "A fixed camera films a wooden table indoors. "
PUSH = "; a stick attached to a black turntable on the right pushes the rightmost purple block."
PROMPT = {  # neutral scene + object; never the outcome or the source trajectory
    "collide_add": "A fixed camera films a light wooden table indoors. A blue ball and a yellow tennis ball roll on the table. " + BOX,
    "collide_del": "A fixed camera films a light wooden table indoors. A blue ball rolls on the table.",
    "collide_rep": "A fixed camera films a light wooden table indoors. A blue ball and a heavy black bowling ball roll on the table; the bowling ball is a real, rigid object.",
    "pass_add": "A fixed camera films a light wooden table indoors. A grey ball and a dark ball roll on the table. " + BOX,
    "train_del": "A fixed camera films a light wooden coffee table indoors. A grey ball rolls on the table.",
    "inbox_add": "A fixed camera films a light wooden table indoors. A large open dark green box lies on its side on the right. A dark ball rolls on the table. " + BOX,
    "inbox_del": "A fixed camera films a light wooden table indoors. A dark ball rolls on the table.",
    "domino_add": DOM + "Six coloured wooden blocks stand upright in a row like dominoes" + PUSH + " A small brown cardboard box stands on the table between two of the blocks; it is a real, rigid object.",
    "domino_del": DOM + "Five coloured wooden blocks stand upright in a row like dominoes, with a wide gap between the pink block and the blue block" + PUSH,
    "carom_a_add": CAROM + " " + BLOCK, "carom_b_add": CAROM + " " + BLOCK, "carom_b_del": CAROM,
}
SEC0 = {  # section 0 (round 25) input dirs -> prompt
    "inputs/piq_ball_hits_duck_center__0": DUCKS + " A yellow rubber duck stands on the right side of the table. A dark ball rolls on the table. " + BOX,
    "inputs/piq_ball_hits_nothing_center__0": DUCKS + " Two small balls rest near the back edge. An orange ball rolls on the table. " + BOX,
    "inputs/piq_ball_train_center__0": "A fixed camera films a light wooden coffee table indoors. A grey ball, a dark ball and an orange ball are on the table, and the balls are moving. " + BOX,
    "inputs/piq_roll_front_box_center__0": "A fixed camera films a light wooden table indoors with a white box standing at the back. A dark ball rolls on the table. " + BOX,
    "inputs/piq_ball_rolls_on_glass_center__0": "A fixed camera films a wooden table indoors against a white wall. A sheet of glass lies on the right part of the table and sticks out beyond its edge. A blue ball rolls on the table. " + BOX,
    "inputs/piq_ball_ramp_center__0": "A fixed camera films a light wooden table indoors. A brown cardboard ramp leans on a blue block on the right side of the table. A yellow tennis ball rolls on the table. " + BOX,
    "inputs2/piq_ball_hits_duck_center__0__del": DUCKS + " A dark ball rolls on the table.",
    "inputs2/piq_ball_hits_duck_center__0__rep": DUCKS + " A heavy black cast-iron kettlebell stands on the right side of the table; it is a real, rigid object. A dark ball rolls on the table.",
}


def write(path, frames, fps=24):
    if av is None:  # the venv with cv2 has imageio-ffmpeg (via cache/vace_site) but no PyAV
        import imageio.v2 as iio2
        iio2.mimwrite(str(path), list(frames), fps=fps, codec="libx264", quality=9, macro_block_size=16)
        return
    with av.open(str(path), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = W, H, "yuv420p"
        st.options = {"crf": "16"}
        for f in frames:
            for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


def edit_alpha(f0, ed, region):
    x0, y0, x1, y1 = region
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 0.8, (y1 - y0) * 0.8
    win = np.zeros(f0.shape[:2], bool)
    win[int(max(cy - hh, 0)):int(cy + hh), int(max(cx - hw, 0)):int(cx + hw)] = True
    d = np.abs(ed.astype(np.int16) - f0.astype(np.int16)).max(-1)
    m = ((d > 18) & win).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= 60:
            keep[lab == k] = 1
    pts = cv2.findNonZero(keep)
    keep = np.zeros_like(keep)
    if pts is not None:
        cv2.fillConvexPoly(keep, cv2.convexHull(pts), 1)
    keep = cv2.dilate(keep, np.ones((7, 7), np.uint8))
    return cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.5)


def comp(a, top, bot):
    return (a[..., None] * top + (1 - a[..., None]) * bot.astype(np.float32)).round().clip(0, 255).astype(np.uint8)


def track(src, plate, t, region):
    """masks of the target from frame t on (stops once it is gone)"""
    x0, y0, x1, y1 = region

    def comps(f):
        m = ndimage.binary_opening(np.abs(src[f].astype(np.int16) - plate.astype(np.int16)).max(-1) > 35, np.ones((5, 5)))
        return ndimage.label(m)
    lab, n = comps(t)
    inside = [(int(((lab == k)[y0:y1, x0:x1]).sum()), k) for k in range(1, n + 1)]
    if not inside or max(inside)[0] <= 50:
        return None
    best = max(inside)[1]
    masks, c = {t: lab == best}, np.array(ndimage.center_of_mass(lab == best))
    for f in range(t + 1, len(src)):
        lab, n = comps(f)
        if n == 0:
            break
        cs = ndimage.center_of_mass(np.ones_like(lab), lab, range(1, n + 1))
        ds = [np.hypot(*(np.array(q) - c)) for q in cs]
        k = int(np.argmin(ds))
        if ds[k] > 100:
            break
        masks[f] = lab == (k + 1)
        c = np.array(cs[k])
    return masks


def main():
    spec = {it["id"]: it for it in json.load(open(R / "runs/r24/items.json"))["items"]}
    for iid, text in PROMPT.items():
        it = spec[iid]
        d = OUT / iid
        d.mkdir(parents=True, exist_ok=True)
        (d / "prompt.txt").write_text(text)
        if (d / "none.mp4").exists():
            continue
        v = np.load(R / "runs/r24/src24" / f"{it['clip']}.npy")
        t24 = int(round(it["t_e"] * 24 / 30))
        idx = np.clip(np.arange(t24 - TE, t24 - TE + T), 0, len(v) - 1)
        src = v[idx]
        ed = np.asarray(Image.open(R / "runs/r24/edits" / f"{iid}.png").convert("RGB"))
        a = edit_alpha(src[TE], ed, it["region"])
        none = src.copy()
        mode, masks = "static", None
        if it["op"] != "add":
            plate = np.median(src[::2], axis=0).astype(np.uint8)
            masks = track(src, plate, TE, it["region"])
            if masks and len(masks) > 10:
                c0 = np.array(ndimage.center_of_mass(masks[TE]))
                c10 = np.array(ndimage.center_of_mass(masks[TE + 10]))
                if np.hypot(*(c10 - c0)) > 15:
                    mode = "tracked"
        if mode == "static":
            for f in range(TE, T):
                none[f] = comp(a, ed.astype(np.float32), src[f])
        else:
            obj = a[..., None] * ed.astype(np.float32)  # the replacing object at t (premultiplied)
            for f in range(TE, T):
                fr = src[f].copy()
                if f in masks:
                    mm = cv2.dilate(masks[f].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
                    fr = comp(cv2.GaussianBlur(mm, (0, 0), 2), plate.astype(np.float32), fr)
                if it["op"] == "replace" and f in masks:
                    dy, dx = np.array(ndimage.center_of_mass(masks[f])) - c0
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    sa = cv2.warpAffine(a, M, (fr.shape[1], fr.shape[0]))
                    so = cv2.warpAffine(obj, M, (fr.shape[1], fr.shape[0]))
                    fr = (so + (1 - sa[..., None]) * fr.astype(np.float32)).round().clip(0, 255).astype(np.uint8)
                none[f] = fr

        def rs(vid):
            return np.stack([cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA) for x in vid])
        write(d / "src.mp4", rs(src))
        write(d / "none.mp4", rs(none))
        (d / "meta.json").write_text(json.dumps({"pair": iid, "t_e": TE, "frames": T, "item": iid, "mode": mode}))
        print(iid, it["op"], mode, "alpha px", int((a > 0.5).sum()), "tracked frames", len(masks) if masks else 0, flush=True)
    for rel, text in SEC0.items():
        (R / "runs/r25" / rel / "prompt.txt").write_text(text)
    print("section-0 prompts", len(SEC0))


if __name__ == "__main__":
    main()
