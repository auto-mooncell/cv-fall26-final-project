"""Round 25: every method on the same realistic edits. The round-24 Qwen-Image-2.1 ADD edits (a cardboard box in the
mover's path) are the interventions __0 of data/real_eval (same box position and t_e), so the physics composite and all
editors can use them. This script
  patch  -> runs/r25/patch/<pair>.npz : the Qwen box as a full-frame RGB + alpha at the clip's native resolution
            (alpha = where the edit changed frame t, cleaned); composite_real.draw_insert pastes it when R25_PATCH is set
  pairs  -> runs/r25/pairs/pair_<pair>.npz : the saved 960x540 inputs (runs/r25/inputs/<pair>/) in the held-out
            pseudo-pair format (480x272, 12 fps, 49 frames: source / cond / target / t_e / insert_mask / meta) for the
            scripts that read that format (eval_heldout_pairs.py, eval_ladder*.py, h3_edit.py)
Usage: r25_prep.py patch | pairs | patch2 | pairs2   (2 = the delete / replace items)"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

R = Path("/path/to/project")
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
ITEMS = {"duck_add": "piq_ball_hits_duck_center__0", "nothing_add": "piq_ball_hits_nothing_center__0",
         "collide_add": "piq_balls_collide_center__0", "pass_add": "piq_two_balls_pass_center__0",
         "train_add": "piq_ball_train_center__0", "front_add": "piq_roll_front_box_center__0",
         "glass_add": "piq_ball_rolls_on_glass_center__0", "ramp_add": "piq_ball_ramp_center__0"}
# delete / replace on the duck clip (one add, one delete, one replace): the duck (track static_0) removed, or swapped
# for the kettlebell; inputs saved under a tagged pair name, held-out format in runs/r25/pairs2
ITEMS2 = {"duck_del": "piq_ball_hits_duck_center__0__del", "duck_rep": "piq_ball_hits_duck_center__0__rep"}
# round 25h: the three main adds re-edited with the box on the mover's ground-contact line (inputs3 / pairs3)
ITEMS3 = {"duck_add_cl": "piq_ball_hits_duck_center__0__cl", "ramp_add_cl": "piq_ball_ramp_center__0__cl",
          "train_add_cl": "piq_ball_train_center__0__cl"}
OUT = R / "runs/r25"


def sel():
    a = sys.argv[1]
    return (ITEMS3, "3") if "3" in a else (ITEMS2, "2") if "2" in a else (ITEMS, "")


def patch():
    spec = {it["id"]: it for it in json.load(open(R / "runs/r24/items.json"))["items"]}
    (OUT / "patch").mkdir(parents=True, exist_ok=True)
    for iid, pair in sel()[0].items():
        it = spec[iid]
        src = np.load(R / "runs/r24/src24" / f"{it['clip']}.npy", mmap_mode="r")
        t = int(round(it["t_e"] * 24 / 30))
        f0 = np.asarray(src[t])
        ed = np.asarray(Image.open(R / "runs/r24/edits" / f"{iid}.png").convert("RGB"))
        assert ed.shape == f0.shape, (ed.shape, f0.shape)
        H, W = f0.shape[:2]
        x0, y0, x1, y1 = it["region"]
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 1.0, (y1 - y0) * 1.0  # 2x the box: shadows
        win = np.zeros((H, W), bool)
        win[int(max(cy - hh, 0)):int(min(cy + hh, H)), int(max(cx - hw, 0)):int(min(cx + hw, W))] = True
        d = np.abs(ed.astype(np.int16) - f0.astype(np.int16)).max(-1)
        m = ((d > 18) & win).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        keep = np.zeros_like(m)
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] >= 60:
                keep[lab == k] = 1
        pts = cv2.findNonZero(keep)  # a box is convex: the hull fills low-contrast faces and holes
        keep = np.zeros_like(keep)
        cv2.fillConvexPoly(keep, cv2.convexHull(pts), 1)
        keep = cv2.dilate(keep, np.ones((5, 5), np.uint8))
        alpha = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.2)
        np.savez_compressed(OUT / "patch" / f"{pair}.npz", rgb=ed, alpha=alpha.astype(np.float16), item=iid)
        vis = (f0 * 0.5 + 0.5 * ed * alpha[..., None] + 0.5 * f0 * (1 - alpha[..., None])).astype(np.uint8)
        y0v, y1v, x0v, x1v = int(max(cy - 2 * hh, 0)), int(min(cy + 2 * hh, H)), int(max(cx - 2 * hw, 0)), int(min(cx + 2 * hw, W))
        crop = np.concatenate([f0[y0v:y1v, x0v:x1v], ed[y0v:y1v, x0v:x1v], (np.repeat(alpha[..., None], 3, -1) * 255).astype(np.uint8)[y0v:y1v, x0v:x1v], vis[y0v:y1v, x0v:x1v]], 1)
        Image.fromarray(crop).save(OUT / "patch" / f"{pair}.jpg")
        print(iid, pair, "t", t, "alpha px", int((alpha > 0.5).sum()), flush=True)


def pairs():
    import eval_pcve_paste as E
    sfx = sel()[1]
    od = OUT / ("pairs" + sfx)
    od.mkdir(parents=True, exist_ok=True)
    for iid, pair in sel()[0].items():
        d = OUT / ("inputs" + sfx) / pair
        if not (d / "none.mp4").exists():
            print("missing inputs", pair); continue
        t_e = json.loads((d / "meta.json").read_text())["t_e"]
        src, t12 = E.down(E.read(d / "src.mp4"), t_e)
        cond, _ = E.down(E.read(d / "none.mp4"), t_e)
        tgt, _ = E.down(E.read(d / "physics.mp4"), t_e)
        a = np.load(OUT / "patch" / f"{pair}.npz")["alpha"].astype(np.float32)
        im = cv2.resize(a, (src.shape[2], src.shape[1]), interpolation=cv2.INTER_AREA) > 0.5
        meta = json.dumps({"kind": "r25_qwen_" + iid.split("_")[-1], "item": iid, "pair": pair, "t_e24": t_e, "fps": 12,
                           "frames": int(len(src))}).encode()
        np.savez_compressed(od / f"pair_{pair}.npz", source=src, cond=cond, target=tgt,
                            t_e=np.int32(t12), insert_mask=im, meta=np.frombuffer(meta, np.uint8))
        print(pair, src.shape, "t_e12", t12, flush=True)


if __name__ == "__main__":
    {"patch": patch, "pairs": pairs, "patch2": patch, "pairs2": pairs, "patch3": patch, "pairs3": pairs}[sys.argv[1]]()
