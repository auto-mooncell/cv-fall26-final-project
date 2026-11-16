"""Round 99e (round-99d pilot: one edited frame cannot cover 80 frames of large motion; failed pixels fell back to
the SOURCE and the input became an edited / unedited patchwork). Keyframe edits + short-range propagation:
  kf    (artref312, GPU): Qwen-Image 2.1 edits the source frames K = 0, 16, 32, 48, 64, 80; frame 0 is round 99's edit,
        every later keyframe gets two images, [source frame k, edited frame 0], and the instruction plus: match the
        second image's edit exactly -> runs/r99/qedit_kf/<vid>_<k>.png
  prop  (cosmos25): frame t takes its two neighbouring keyframes a <= t <= b, warps each with a composed chain of
        frame-to-frame flows (<= 16 steps, forward-backward check > max(3 px, 10 % of the flow) marks a pixel invalid),
        blends them by temporal distance where both are valid, takes the valid one otherwise; pixels neither covers are
        inpainted (Telea) from the warped edit around them (never the source) and stay in the region.
        local_change / creative_edit: alpha and region = object mask U warped edit footprint (|edit - source| > 24 at
        the keyframe, near the object); a footprint over 35 % of the frame -> whole-frame route. global_style: whole frame.
  -> runs/r99/inputs_R5/<vid>, zones_R5/<vid>.npz; collect -> runs/r99/R5/<vid>.npz (h3_R5)"""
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
KF = (0, 16, 32, 48, 64, 80)
MATCH = (" The second image shows the same edit already applied to an earlier frame of this same video: make this frame's "
         "edit match it exactly (the same new objects, colours, materials and style), and keep everything the "
         "instruction does not change identical to the first image.")


def kf():
    import time
    import torch
    from diffusers import QwenImage21Pipeline
    import r37_run as R37
    import r99
    d = C.O / "qedit_kf"
    d.mkdir(parents=True, exist_ok=True)
    pipe = None
    for vid, v in C.items().items():
        if v["cat"] not in CATS:
            continue
        s = None
        ed0 = Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB")
        for k in KF[1:]:
            dst = d / f"{vid}_{k}.png"
            claim = Path(str(dst) + ".claim")
            if dst.exists():
                continue
            try:
                os.close(os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                if time.time() - claim.stat().st_mtime < 900:
                    continue
                claim.touch()
            if pipe is None:
                pipe = QwenImage21Pipeline.from_pretrained(R37.QI, torch_dtype=torch.bfloat16).to("cuda")
                pipe.set_progress_bar_config(disable=True)
            if s is None:
                s = C.src(vid)
            ins = v["prompt"].replace("Overlay an animated", "Add a").replace("Add an animated", "Add a")
            if v["cat"] in ("local_change", "creative_edit"):
                ins += r99.KEEP
            ins += MATCH
            big = Image.fromarray(s[min(k, len(s) - 1)]).resize((1280, 720), Image.LANCZOS)
            out = pipe(prompt=ins, image=[big, ed0.resize((1280, 720), Image.LANCZOS)], num_inference_steps=40,
                       generator=torch.Generator("cuda").manual_seed(42)).images[0]
            Image.fromarray(np.asarray(out.convert("RGB").resize((C.W, C.H), Image.LANCZOS))).save(dst)
            claim.unlink(missing_ok=True)
            print(vid, k, "edited", flush=True)


def chain(gray, a, t, dis, flows, W, H):
    """composed map frame t -> keyframe a (|t - a| <= 16) with validity"""
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    step = -1 if t > a else 1
    mx, my, valid = xs.copy(), ys.copy(), np.ones((H, W), bool)
    cur = a
    while cur != t:
        nxt = cur - step  # one frame closer to t
        key = (nxt, cur)
        if key not in flows:
            fb = dis.calc(gray[nxt], gray[cur], None)  # nxt -> cur
            ff = dis.calc(gray[cur], gray[nxt], None)  # cur -> nxt
            qx, qy = xs + fb[..., 0], ys + fb[..., 1]
            bx = qx + cv2.remap(ff[..., 0], qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e4)
            by = qy + cv2.remap(ff[..., 1], qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e4)
            ok = np.hypot(bx - xs, by - ys) < np.maximum(3.0, 0.1 * np.hypot(fb[..., 0], fb[..., 1]))
            ok &= (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)
            ok = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            flows[key] = (qx, qy, ok)
        qx, qy, ok = flows[key]
        mx = cv2.remap(mx, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        my = cv2.remap(my, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        valid = (cv2.remap(valid.astype(np.uint8), qx, qy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0) & ok
        cur = nxt
    return mx, my, valid


def prop():
    import r30_inputs as R30
    vl = json.load(open(C.O / "vlm.json"))
    (C.O / "zones_R5").mkdir(exist_ok=True)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    k = lambda s: np.ones((s, s), np.uint8)
    for vid, v in C.items().items():
        cat = v["cat"]
        if cat not in CATS:
            continue
        d = C.O / "inputs_R5" / vid
        if (d / "meta.json").exists():
            continue
        s = C.src(vid)
        T, H, W = len(s), C.H, C.W
        K = [x for x in KF if x < T]
        eds = {0: np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB"))}
        miss = [x for x in K[1:] if not (C.O / "qedit_kf" / f"{vid}_{x}.png").exists()]
        if miss:
            print("skip (keyframes missing)", vid, miss, flush=True)
            continue
        for x in K[1:]:
            eds[x] = np.asarray(Image.open(C.O / "qedit_kf" / f"{vid}_{x}.png").convert("RGB"))
        if K[-1] != T - 1:
            K.append(T - 1)
            eds[T - 1] = None  # no keyframe at the clip end: only the earlier one is used there
        m = mask_of(vid) if cat != "global_style" else None
        if cat != "global_style" and m is None:
            print("skip (no track)", vid, flush=True)
            continue
        whole = cat == "global_style"
        foot = {}
        if not whole:
            for x, e in eds.items():
                if e is None:
                    continue
                diff = cv2.GaussianBlur(np.abs(e.astype(np.float32) - s[x].astype(np.float32)).max(-1), (0, 0), 2) > 24
                diff = cv2.morphologyEx(cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, k(5)), cv2.MORPH_CLOSE, k(9))
                _, lab = cv2.connectedComponents(diff)
                near = cv2.dilate(m[x], k(31)) > 0
                foot[x] = np.isin(lab, [c for c in np.unique(lab[near & (diff > 0)]) if c]).astype(np.uint8)
            if foot[0].mean() > 0.35:
                whole = True
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in s]
        flows = {}
        out = np.empty_like(s)
        z = np.zeros((T, H, W), bool)
        holes = []
        for t in range(T):
            a = max(x for x in K if x <= t and eds[x] is not None)
            b = min([x for x in K if x >= t and eds[x] is not None] or [a])
            parts = []
            for kk in sorted({a, b}):
                mx, my, val = chain(gray, kk, t, dis, flows, W, H) if kk != t else (None, None, np.ones((H, W), bool))
                w = eds[kk] if kk == t else cv2.remap(eds[kk], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                fq = None
                if not whole:
                    fq = foot[kk] if kk == t else cv2.remap(foot[kk], mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
                wt = 1.0 if a == b else 1.0 - abs(t - kk) / (b - a)
                parts.append((w.astype(np.float32), val, fq, wt))
            num = np.zeros((H, W, 3), np.float32)
            den = np.zeros((H, W), np.float32)
            fqs = np.zeros((H, W), np.uint8)
            for w, val, fq, wt in parts:
                num += w * (val * wt)[..., None]
                den += val * wt
                if fq is not None:
                    fqs |= fq & val.astype(np.uint8)
            hole = den <= 1e-6
            img = (num / np.maximum(den, 1e-6)[..., None]).clip(0, 255).astype(np.uint8)
            if hole.any():
                img = cv2.inpaint(img, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
            holes.append(hole.mean())
            if whole:
                out[t] = img
                z[t] = True
            else:
                obj = ((m[t] > 0) | (fqs > 0)).astype(np.uint8)
                al = cv2.GaussianBlur(cv2.dilate(obj, k(7)).astype(np.float32), (0, 0), 2.0)[..., None]
                out[t] = (al * img + (1 - al) * s[t]).round().clip(0, 255).astype(np.uint8)
                z[t] = (cv2.dilate(obj, k(19)) > 0) | (hole & (cv2.dilate(obj, k(19)) > 0))
            if t % 8 == 0:
                flows = {kk: vv for kk, vv in flows.items() if min(kk) >= t - 17}
        z[0] = False
        zz = np.stack([cv2.resize(f.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0 for f in z])[IDX]
        np.savez_compressed(C.O / "zones_R5" / f"{vid}.npz", zone=np.packbits(zz.reshape(-1)))
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", out[IDX])
        R30.write(d / "src.mp4", out[IDX])
        (d / "prompt.txt").write_text(vl[vid].get("caption", v["prompt"]).strip() + "\n")
        json.dump({"pair": vid, "t_e": 0, "frames": 96, "arm": "r99e keyframe edits", "kind": cat, "whole": whole},
                  open(d / "meta.json", "w"))
        print(vid, cat, "whole" if whole else "local", "max hole %.3f" % max(holes), "zone %.3f" % zz[1:].mean(), flush=True)


def collect():
    (C.O / "R5").mkdir(exist_ok=True)
    for p in sorted((C.O / "h3_R5").glob("*__f1_s42.npz")):
        vid = p.name.split("__")[0]
        dst = C.O / "R5" / f"{vid}.npz"
        if not dst.exists():
            C.save(dst, np.load(p)["gen"])
    print("collected", flush=True)


if __name__ == "__main__":
    {"kf": kf, "prop": prop, "collect": collect}[sys.argv[1]]()
