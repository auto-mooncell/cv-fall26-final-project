"""Round 99g (99f pilot: the source injected at 0.9 pulled every frame back to the source; 99d: propagation failures
shown as source pixels gave an edited / unedited patchwork). 99d propagation, but every pixel the forward-backward check
rejects is FREE (pure noise, drawn by H3 from the edited context and the style caption) instead of the source pixel;
reliable pixels are injected at 0.85. Prompts = round-99e style-naming captions.
(based on) Round 99d (round-99c blind judging, user rule: a loss is an input bug first). The propagated inputs were broken
before H3 saw them:
  1 long-range flow: every frame was warped straight back to frame 0 (DIS, up to 80 frames apart, no consistency
    check); with large motion the edit tore into shreds and black holes by frame 60 (0043, 0017 style; 0322 face).
  2 the 151 px cap on the edit footprint (round 99c) cut scene-level creative edits into a rectangle (0330, 0331).
Fix (one propagation method for local_change, creative_edit, global_style):
  the per-pixel map to frame 0 is COMPOSED from frame-to-frame flows (t -> t-1), so every flow is short-range; a pixel
  whose forward-backward check fails (> max(3 px, 10 % of the flow)) at any step is invalid from then on: it shows the source pixel and
  stays in the region, so H3 regenerates it; the edited frame is sampled once per frame through the composed map
  (no repeated resampling blur).
  footprint: |edit - source frame 0| > 24 (components touching the object mask dilated 31 px), no cap; if it covers
  more than 35 % of the frame (or the category is global_style) the clip takes the whole-frame route (region = frame).
  background_change keeps round 99c (homography, no flow).
  prop (cosmos25) -> runs/r99/inputs_R7/<vid>, zones_R7/<vid>.npz;  collect -> runs/r99/R4/<vid>.npz (from h3_R7)"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402
from r99b import IDX  # noqa: E402
from r99c import mask_of  # noqa: E402

CATS = ("local_change", "creative_edit", "global_style")


def prop():
    import r30_inputs as R30
    vl = json.load(open(C.O / "vlm.json"))
    vl.update(json.load(open(C.O / "vlm_r5.json")))
    (C.O / "zones_R7").mkdir(exist_ok=True)
    (C.O / "free_R7").mkdir(exist_ok=True)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    k = lambda s: np.ones((s, s), np.uint8)
    only = os.environ.get("R99G_ONLY", "")
    for vid, v in C.items().items():
        cat = v["cat"]
        if cat not in CATS or (only and vid not in only.split(",")):
            continue
        d = C.O / "inputs_R7" / vid
        if (d / "meta.json").exists():
            continue
        s = C.src(vid)
        T, H, W = len(s), C.H, C.W
        ed = np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB"))
        m = mask_of(vid) if cat != "global_style" else None
        if cat != "global_style" and m is None:
            print("skip (no track)", vid, flush=True)
            continue
        whole = cat == "global_style"
        q = None
        if not whole:
            diff = cv2.GaussianBlur(np.abs(ed.astype(np.float32) - s[0].astype(np.float32)).max(-1), (0, 0), 2) > 24
            diff = cv2.morphologyEx(cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, k(5)), cv2.MORPH_CLOSE, k(9))
            _, lab = cv2.connectedComponents(diff)
            near = cv2.dilate(m[0], k(31)) > 0
            q = np.isin(lab, [c for c in np.unique(lab[near & (diff > 0)]) if c]).astype(np.uint8)
            if q.mean() > 0.35:
                whole = True
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in s]
        xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        mx, my = xs.copy(), ys.copy()  # composed map frame t -> frame 0
        valid = np.ones((H, W), bool)
        out = np.empty_like(s)
        z = np.zeros((T, H, W), bool)
        fr_free = np.zeros((T, H, W), bool)
        inv_frac = []
        for t in range(T):
            if t:
                fb = dis.calc(gray[t], gray[t - 1], None)  # t -> t-1
                ff = dis.calc(gray[t - 1], gray[t], None)  # t-1 -> t
                qx, qy = xs + fb[..., 0], ys + fb[..., 1]
                bx = qx + cv2.remap(ff[..., 0], qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e4)
                by = qy + cv2.remap(ff[..., 1], qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e4)
                ok = np.hypot(bx - xs, by - ys) < np.maximum(3.0, 0.1 * np.hypot(fb[..., 0], fb[..., 1]))
                ok &= (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)
                mx2 = cv2.remap(mx, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                my2 = cv2.remap(my, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                vprev = cv2.remap(valid.astype(np.uint8), qx, qy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
                # round 99d fix: no per-step erosion (it compounded to ~90 % invalid by frame 80); isolated
                # check failures (textureless pixels) are closed, only coherent failures stay invalid
                okc = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_CLOSE, k(5)) > 0
                mx, my, valid = mx2, my2, vprev & okc
            w = cv2.remap(ed, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if (~valid).any():  # no source pixels: smooth fill as a neutral start, the region is free for H3
                w = cv2.inpaint(w, (~valid).astype(np.uint8), 5, cv2.INPAINT_TELEA)
            fr_free[t] = ~valid
            inv_frac.append(1 - valid.mean())
            if whole:
                out[t] = w
                z[t] = True
            else:
                qt = cv2.remap(q, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) & valid.astype(np.uint8)
                obj = ((m[t] > 0) | (qt > 0)).astype(np.uint8)
                a = cv2.GaussianBlur(cv2.dilate(obj, k(7)).astype(np.float32), (0, 0), 2.0)[..., None]
                out[t] = (a * w + (1 - a) * s[t]).round().clip(0, 255).astype(np.uint8)
                z[t] = cv2.dilate(obj, k(19)) > 0
        z[0] = False
        fr_free &= z
        fz = np.stack([cv2.resize(cv2.dilate(f.astype(np.uint8), k(9)), (640, 360), interpolation=cv2.INTER_NEAREST) > 0 for f in fr_free])[IDX]
        np.savez_compressed(C.O / "free_R7" / f"{vid}.npz", free=np.packbits(fz.reshape(-1)))
        zz = np.stack([cv2.resize(f.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0 for f in z])[IDX]
        np.savez_compressed(C.O / "zones_R7" / f"{vid}.npz", zone=np.packbits(zz.reshape(-1)))
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", out[IDX])
        R30.write(d / "src.mp4", out[IDX])
        (d / "prompt.txt").write_text(vl[vid].get("caption", v["prompt"]).strip() + "\n")
        json.dump({"pair": vid, "t_e": 0, "frames": 96, "arm": "r99g propagated edit, rejected pixels free", "kind": cat, "whole": whole},
                  open(d / "meta.json", "w"))
        print(vid, cat, "whole" if whole else "local", "invalid at end %.3f" % inv_frac[-1], "zone %.3f" % zz[1:].mean(), flush=True)


def collect():
    (C.O / "R7").mkdir(exist_ok=True)
    for p in sorted((C.O / "h3_R7").glob("*__f1_s42.npz")):
        vid = p.name.split("__")[0]
        dst = C.O / "R7" / f"{vid}.npz"
        if not dst.exists():
            C.save(dst, np.load(p)["gen"])
    print("collected", flush=True)


if __name__ == "__main__":
    {"prop": prop, "collect": collect}[sys.argv[1]]()
