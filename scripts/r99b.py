"""Round 99b (amendment before any judging of the region categories; low-level input errors are shared):
the round-99 region route gave H3 the edit in pinned frame 0 only. With the source injected (R85) the region reverts to
the source after frame 0 (wildflowers vanish, the background returns); without (R100) the region is free and frame 0
jumps in tone; the dilated subject mask kept a ring of the old background (halo). Fix, the Copy principle: the edited
frame is PROPAGATED into every frame before H3, and that video is both the condition and the proxy.
  local_change / creative_edit: optical flow (DIS) from frame t back to frame 0 on the source; the edited frame warped by
      it, inside the object's SAM 2 mask at t (feathered) -> region = the mask dilated 19 px
  background_change: the edited frame warped by the camera homography 0 -> t (round-50 SIFT/RANSAC), the subject's
      SAM 2 pixels at t composited on top (mask eroded 2 px, feathered) -> region = a 15 px band around the subject
      boundary plus pixels the warp leaves uncovered
  global_style: the edited frame warped by the flow t -> 0, whole frame -> region = whole frame
  H3 f1, inject 0.85, seed 42 -> runs/r99/R2/<vid>.npz.
  prop (cosmos25) -> runs/r99/inputs_R2/<vid>, zones_R2/<vid>.npz;  collect -> R2/<vid>.npz"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402

REGION = ("local_change", "creative_edit", "background_change", "global_style")
IDX = np.round(np.arange(96) * 80 / 95).astype(int)


def flow_back(g_t, g_0, dis):
    """per-pixel map for frame t into frame 0 (flow t -> 0)"""
    f = dis.calc(g_t, g_0, None)
    h, w = g_t.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return xs + f[..., 0], ys + f[..., 1]


def prop():
    import r30_inputs as R30
    import r50_stab as R50
    import r51_common as C51
    vl = json.load(open(C.O / "vlm.json"))
    (C.O / "zones_R2").mkdir(exist_ok=True)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for vid, v in C.items().items():
        cat = v["cat"]
        if cat not in REGION:
            continue
        d = C.O / "inputs_R2" / vid
        if (d / "meta.json").exists():
            continue
        s = C.src(vid)
        T = len(s)
        ed = np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB"))
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in s]
        m = None
        if cat != "global_style":
            tp = C.O / "tracks" / f"{vid}.npz"
            if not tp.exists():
                print("skip (no track)", vid, flush=True)
                continue
            m = C51.unpack(np.load(tp)["mask"]).astype(np.uint8)
            m = np.stack([cv2.resize(f, (C.W, C.H), interpolation=cv2.INTER_NEAREST) for f in m])
        out = np.empty_like(s)
        z = np.zeros((T, C.H, C.W), bool)
        if cat == "background_change":
            Hs = R50.homographies(s)
            H0 = np.linalg.inv(Hs[0])
        for t in range(T):
            if cat == "background_change":
                Hk = Hs[t] @ H0
                bg = cv2.warpPerspective(ed, Hk, (C.W, C.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                cov = cv2.warpPerspective(np.ones((C.H, C.W), np.uint8), Hk, (C.W, C.H), flags=cv2.INTER_NEAREST) > 0
                a = cv2.GaussianBlur(cv2.erode(m[t], np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)[..., None]
                out[t] = (a * s[t] + (1 - a) * bg).round().clip(0, 255).astype(np.uint8)
                band = (cv2.dilate(m[t], np.ones((15, 15), np.uint8)) > 0) & ~(cv2.erode(m[t], np.ones((15, 15), np.uint8)) > 0)
                z[t] = band | ~cov
            else:
                mx, my = flow_back(gray[t], gray[0], dis) if t else (None, None)
                w = ed if t == 0 else cv2.remap(ed, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                if cat == "global_style":
                    out[t] = w
                    z[t] = True
                else:
                    a = cv2.GaussianBlur(cv2.dilate(m[t], np.ones((7, 7), np.uint8)).astype(np.float32), (0, 0), 2.0)[..., None]
                    out[t] = (a * w + (1 - a) * s[t]).round().clip(0, 255).astype(np.uint8)
                    z[t] = cv2.dilate(m[t], np.ones((19, 19), np.uint8)) > 0
        z[0] = False
        zz = np.stack([cv2.resize(f.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0 for f in z])[IDX]
        np.savez_compressed(C.O / "zones_R2" / f"{vid}.npz", zone=np.packbits(zz.reshape(-1)))
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", out[IDX])
        R30.write(d / "src.mp4", out[IDX])
        (d / "prompt.txt").write_text(vl[vid].get("caption", v["prompt"]).strip() + "\n")
        json.dump({"pair": vid, "t_e": 0, "frames": 96, "arm": "r99b propagated edit", "kind": cat}, open(d / "meta.json", "w"))
        print(vid, cat, "zone %.3f" % zz[1:].mean(), flush=True)


def collect():
    (C.O / "R2").mkdir(exist_ok=True)
    for p in sorted((C.O / "h3_R2").glob("*__f1_s42.npz")):
        vid = p.name.split("__")[0]
        dst = C.O / "R2" / f"{vid}.npz"
        if not dst.exists():
            C.save(dst, np.load(p)["gen"])
    print("collected", flush=True)


if __name__ == "__main__":
    {"prop": prop, "collect": collect}[sys.argv[1]]()
