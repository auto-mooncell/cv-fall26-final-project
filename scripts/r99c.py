"""Round 99c (design audit 11-15, before any judging of the round-99b region categories). Three input flaws in r99b:
  1 background_change: the Qwen edit frame still contains the subject at its frame-0 place; warped by the camera
    homography it showed a second, ghost subject wherever the subject had moved (0132: a dark shoulder at frame 95).
    -> the subject is removed from the edit frame first (MiniMax-Remover, still clip, SAM 2 mask at frame 0 dilated
    21 px), and the pixels the moving subject uncovers join the region.
  2 background_change: pixels the homography leaves uncovered were BORDER_REPLICATE streaks in the proxy (0134, 0136)
    -> Telea-filled (smooth; they are in the region, H3 regenerates them at sigma 0.85).
  3 local_change / creative_edit: only the source object's silhouette (+7 px) took the edit, so any shape change (a
    bigger hat, a different creature) was cut off in every frame and the region could not hold it.
    -> the edit's own footprint (|Qwen edit - source frame 0| > 24, components touching the object mask dilated 31 px),
    warped with the same flow, joins the object mask for the alpha (+7 px) and the region (+19 px).
  global_style is unchanged (round-99b inputs).
  cleanbg (cosmos25, GPU) -> runs/r99/qedit_bg/<vid>.png
  prop    (cosmos25)      -> runs/r99/inputs_R3/<vid>, zones_R3/<vid>.npz
  collect                 -> runs/r99/R3/<vid>.npz (from h3_R3)"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402
from r99b import IDX, flow_back  # noqa: E402

CATS = ("local_change", "creative_edit", "background_change")
R = Path("/path/to/project")


def mask_of(vid):
    import r51_common as C51
    tp = C.O / "tracks" / f"{vid}.npz"
    if not tp.exists():
        return None
    m = C51.unpack(np.load(tp)["mask"]).astype(np.uint8)
    return np.stack([cv2.resize(f, (C.W, C.H), interpolation=cv2.INTER_NEAREST) for f in m])


def cleanbg():
    import torch
    repo, wts = R / "third_party/MiniMax-Remover", R / "weights/minimax-remover"
    sys.path.insert(0, str(repo))
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import UniPCMultistepScheduler
    from pipeline_minimax_remover import Minimax_Remover_Pipeline
    from transformer_minimax_remover import Transformer3DModel
    W, H, NF = 832, 480, 33
    (C.O / "qedit_bg").mkdir(exist_ok=True)
    pipe = None
    for vid, v in C.items().items():
        if v["cat"] != "background_change" or (C.O / "qedit_bg" / f"{vid}.png").exists():
            continue
        m = mask_of(vid)
        if m is None:
            continue
        ed = np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB"))
        mk0 = cv2.dilate(m[0], np.ones((21, 21), np.uint8))
        if pipe is None:
            pipe = Minimax_Remover_Pipeline(transformer=Transformer3DModel.from_pretrained(str(wts / "transformer"), torch_dtype=torch.float16),
                                            vae=AutoencoderKLWan.from_pretrained(str(wts / "vae"), torch_dtype=torch.float16),
                                            scheduler=UniPCMultistepScheduler.from_pretrained(str(wts / "scheduler"))).to("cuda")
        im = np.asarray(Image.fromarray(ed).resize((W, H), Image.BICUBIC))
        mk = np.asarray(Image.fromarray(mk0 * 255).resize((W, H), Image.NEAREST)) > 127
        img = torch.from_numpy(np.repeat(im[None], NF, 0)).float() / 127.5 - 1.0
        msk = torch.from_numpy(np.repeat(mk[None, ..., None], NF, 0).astype(np.float32))
        out = pipe(images=img, masks=msk, num_frames=NF, height=H, width=W, num_inference_steps=12,
                   generator=torch.Generator("cuda").manual_seed(42), iterations=6).frames[0]
        f = (np.asarray(out).mean(0) * 255).round().clip(0, 255).astype(np.uint8)
        f = np.asarray(Image.fromarray(f).resize((ed.shape[1], ed.shape[0]), Image.BICUBIC))
        a = cv2.GaussianBlur(mk0.astype(np.float32), (0, 0), 3)[..., None]
        Image.fromarray((a * f + (1 - a) * ed).round().clip(0, 255).astype(np.uint8)).save(C.O / "qedit_bg" / f"{vid}.png")
        print(vid, "subject removed from the edit frame", int(mk0.sum()), flush=True)


def prop():
    import r30_inputs as R30
    import r50_stab as R50
    vl = json.load(open(C.O / "vlm.json"))
    (C.O / "zones_R3").mkdir(exist_ok=True)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    k = lambda s: np.ones((s, s), np.uint8)
    for vid, v in C.items().items():
        cat = v["cat"]
        if cat not in CATS:
            continue
        d = C.O / "inputs_R3" / vid
        if (d / "meta.json").exists():
            continue
        m = mask_of(vid)
        if m is None:
            print("skip (no track)", vid, flush=True)
            continue
        s = C.src(vid)
        T = len(s)
        out = np.empty_like(s)
        z = np.zeros((T, C.H, C.W), bool)
        if cat == "background_change":
            bgp = C.O / "qedit_bg" / f"{vid}.png"
            if not bgp.exists():
                print("skip (no clean background)", vid, flush=True)
                continue
            ed = np.asarray(Image.open(bgp).convert("RGB"))
            Hs = R50.homographies(s)
            H0 = np.linalg.inv(Hs[0])
            for t in range(T):
                Hk = Hs[t] @ H0
                bg = cv2.warpPerspective(ed, Hk, (C.W, C.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                cov = cv2.warpPerspective(np.ones((C.H, C.W), np.uint8), Hk, (C.W, C.H), flags=cv2.INTER_NEAREST) > 0
                if (~cov).any():
                    bg = cv2.inpaint(bg, (~cov).astype(np.uint8), 5, cv2.INPAINT_TELEA)
                a = cv2.GaussianBlur(cv2.erode(m[t], k(5)).astype(np.float32), (0, 0), 1.5)[..., None]
                out[t] = (a * s[t] + (1 - a) * bg).round().clip(0, 255).astype(np.uint8)
                band = (cv2.dilate(m[t], k(15)) > 0) & ~(cv2.erode(m[t], k(15)) > 0)
                # where the frame-0 subject was (its pixels are MiniMax's fill) and the subject is not now
                was = cv2.warpPerspective(cv2.dilate(m[0], k(21)), Hk, (C.W, C.H), flags=cv2.INTER_NEAREST) > 0
                z[t] = band | ~cov | (was & ~(cv2.erode(m[t], k(15)) > 0))
        else:
            ed = np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB"))
            gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in s]
            diff = cv2.GaussianBlur(np.abs(ed.astype(np.float32) - s[0].astype(np.float32)).max(-1), (0, 0), 2) > 24
            diff = cv2.morphologyEx(cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, k(5)), cv2.MORPH_CLOSE, k(9))
            _, lab = cv2.connectedComponents(diff)
            near = cv2.dilate(m[0], k(31)) > 0
            q = np.isin(lab, [c for c in np.unique(lab[near & (diff > 0)]) if c])
            q = (q & (cv2.dilate(m[0], k(151)) > 0)).astype(np.uint8)  # a global tone shift is not a shape change
            for t in range(T):
                if t:
                    mx, my = flow_back(gray[t], gray[0], dis)
                    w = cv2.remap(ed, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    qt = cv2.remap(q, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
                else:
                    w, qt = ed, q
                obj = ((m[t] > 0) | (qt > 0)).astype(np.uint8)
                a = cv2.GaussianBlur(cv2.dilate(obj, k(7)).astype(np.float32), (0, 0), 2.0)[..., None]
                out[t] = (a * w + (1 - a) * s[t]).round().clip(0, 255).astype(np.uint8)
                z[t] = cv2.dilate(obj, k(19)) > 0
            print(vid, "edit footprint outside the object mask: %d px" % int((q > 0).sum() - ((q > 0) & (m[0] > 0)).sum()), flush=True)
        z[0] = False
        zz = np.stack([cv2.resize(f.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0 for f in z])[IDX]
        np.savez_compressed(C.O / "zones_R3" / f"{vid}.npz", zone=np.packbits(zz.reshape(-1)))
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", out[IDX])
        R30.write(d / "src.mp4", out[IDX])
        (d / "prompt.txt").write_text(vl[vid].get("caption", v["prompt"]).strip() + "\n")
        json.dump({"pair": vid, "t_e": 0, "frames": 96, "arm": "r99c propagated edit", "kind": cat}, open(d / "meta.json", "w"))
        print(vid, cat, "zone %.3f" % zz[1:].mean(), flush=True)


def collect():
    (C.O / "R3").mkdir(exist_ok=True)
    for p in sorted((C.O / "h3_R3").glob("*__f1_s42.npz")):
        vid = p.name.split("__")[0]
        dst = C.O / "R3" / f"{vid}.npz"
        if not dst.exists():
            C.save(dst, np.load(p)["gen"])
    print("collected", flush=True)


if __name__ == "__main__":
    {"cleanbg": cleanbg, "prop": prop, "collect": collect}[sys.argv[1]]()
