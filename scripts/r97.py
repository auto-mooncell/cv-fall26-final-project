"""Round 97 (pre-registered in RESEARCH.md): the CURRENT workflow on
VOID's six showcase clips, where round 56's early pipeline (edited frame 0 + text, whole-frame H3) lost 14 vs 18.
Workflow Z (rounds 74 / 80 / 82), with the same user-drawn object mask VOID gets (its quadmask's remove region, values
0 and 63); VOID's affected region (127) is NOT used by Z (only for the fidelity read-out):
  route:  render if the object mask (dilated 25 px) touches moving pixels of the source outside the object at any frame
          (frame k vs k-2 mean |diff| > 25, components >= 60 px; round-74 idea, no VLM), else remover
  remove: ROSE removes the object (mask dilated 15 px, all frames), seeds 42 / 2 / 3; remover route: Z = this video
  render: none.mp4 = the ROSE video; region = moving pixels from t_e on + the object mask, united over frames, dilated
          25 px (round-82 rule; if > 60 % of the frame: object mask dilated 61 px); prompt = round-56 L prompt (caption +
          layer text, unchanged); H3 f1, --zone, no injection, seeds 42 / 2 / 3
  prep (cosmos25) -> runs/r97/{route.json, masks/<clip>.npz}; remove (ROSE env, GPU) -> runs/r97/rose/<clip>__s<S>.npz
  inputs (cosmos25) -> runs/r97/inputs/<clip>, runs/r97/zones/<clip>.npz; render: pool (r25_h3real19)
  assemble (cosmos25) -> runs/r97/Z/<clip>__s<S>.npz (gen 96 x 360 x 640); sheets -> runs/r97/blind (key rng 9797)
  fid (cosmos25) -> runs/r97/fid.json: PSNR vs the source where VOID's quadmask is 'keep' (255), per arm"""
import json
import os
import random
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r97"
SEEDS = (42, 2, 3)


def clips():
    import r56
    return list(r56.CLIPS)


def quad(c):
    """VOID's quadmask on our 96-frame 960x544 clock (frame t = 12 fps frame t // 2, centre crop like the source)"""
    import r56
    from PIL import Image
    q = r56.read(r56.O / "void_in" / c / "quadmask_0.mp4")[..., 0]
    out = []
    for t in range(96):
        f = q[min(t // 2, len(q) - 1)]
        h, w = f.shape
        if w / h > r56.W / r56.H:
            cw = round(h * r56.W / r56.H)
            f = f[:, (w - cw) // 2:(w - cw) // 2 + cw]
        else:
            ch = round(w * r56.H / r56.W)
            f = f[(h - ch) // 2:(h - ch) // 2 + ch]
        out.append(np.asarray(Image.fromarray(f).resize((r56.W, r56.H), Image.NEAREST)))
    return np.stack(out)


def prep():
    import cv2
    from scipy import ndimage
    import r56
    (O / "masks").mkdir(parents=True, exist_ok=True)
    route = {}
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    for c in clips():
        q = quad(c)
        obj = q < 96            # 0 = remove, 63 = remove & affected
        keep = q > 192          # 255 = keep (fidelity read-out only)
        s = r56.src(c).astype(np.float32)
        hit, mv_any = [], np.zeros(obj.shape[1:], bool)
        for k in range(2, 96):
            mv = np.abs(s[k] - s[k - 2]).mean(-1) > 25
            lab, n = ndimage.label(mv)
            if n:
                sz = ndimage.sum(mv, lab, range(1, n + 1))
                mv = np.isin(lab, 1 + np.nonzero(sz >= 60)[0])
            ob = cv2.dilate(obj[k].astype(np.uint8), k25) > 0
            other = mv & ~(cv2.dilate(obj[k].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0)
            mv_any |= mv
            if (ob & other).sum() >= 60:
                hit.append(k)
        route[c] = {"route": "render" if hit else "remover", "contact_frames": hit[:10], "n_contact_frames": len(hit),
                    "obj_frac": round(float(obj.mean()), 4)}
        np.savez_compressed(O / "masks" / f"{c}.npz", obj=np.packbits(obj), keep=np.packbits(keep),
                            mv=np.packbits(mv_any), shape=np.array(obj.shape))
        print(c, route[c], flush=True)
    json.dump(route, open(O / "route.json", "w"), indent=1)


def masks(c):
    z = np.load(O / "masks" / f"{c}.npz")
    sh = tuple(z["shape"])
    n = int(np.prod(sh))
    return (np.unpackbits(z["obj"])[:n].reshape(sh).astype(bool), np.unpackbits(z["keep"])[:n].reshape(sh).astype(bool),
            np.unpackbits(z["mv"])[:n // sh[0]].reshape(sh[1:]).astype(bool))


def remove():
    import cv2
    import torch
    from PIL import Image
    import r56
    import r67_rose as RO
    sys.path.insert(0, str(RO.REPO))  # 11-16 fix: the ROSE package lives in the ROSE checkout (round 120's runner adds it the same way)
    from rose.utils.utils import get_video_and_mask
    H, W, NF = 480, 832, 97
    (O / "rose").mkdir(parents=True, exist_ok=True)
    pipe = None
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    for c in clips():
        for s in SEEDS:
            dst = O / "rose" / f"{c}__s{s}.npz"
            claim = Path(str(dst) + ".claim")
            if dst.exists():
                continue
            try:
                fd = os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
            except FileExistsError:
                if time.time() - claim.stat().st_mtime < 1200:
                    continue
                claim.touch()
            if pipe is None:
                pipe = RO.build()
            t0 = time.time()
            src = r56.src(c)
            obj, _, _ = masks(c)
            idx = [min(t, 95) for t in range(NF)]
            fr = [np.asarray(Image.fromarray(src[k]).resize((W, H), Image.BICUBIC)) for k in idx]
            mk = [np.asarray(Image.fromarray((cv2.dilate(obj[k].astype(np.uint8), k15) > 0).astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) for k in idx]
            vid_t, mask_t, _, _ = get_video_and_mask(input_video_path=fr, video_length=NF, sample_size=[H, W], input_mask_path=mk)
            with torch.no_grad():
                res = pipe(prompt="", video=vid_t, mask_video=mask_t, num_frames=NF, num_inference_steps=50,
                           generator=torch.Generator("cuda").manual_seed(s)).videos
            v = RO.to_thwc(res)[:96]
            np.savez_compressed(dst, v=v)
            claim.unlink(missing_ok=True)
            print(c, s, v.shape, f"{time.time() - t0:.0f} s", flush=True)
    print("remove done", flush=True)


def inputs():
    import cv2
    import r56
    import r66
    route = json.load(open(O / "route.json"))
    (O / "zones").mkdir(parents=True, exist_ok=True)
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k61 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    for c in clips():
        if route[c]["route"] != "render":
            continue
        obj, _, mv = masks(c)
        u = (mv | obj.any(0)).astype(np.uint8)
        z1 = cv2.dilate(u, k25) > 0
        how = "moving"
        if z1.mean() > 0.6:
            z1 = cv2.dilate(obj.any(0).astype(np.uint8), k61) > 0
            how = "object"
        zz = np.zeros((96, 360, 640), bool)
        zs = cv2.resize(z1.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
        zz[:] = zs
        np.savez_compressed(O / "zones" / f"{c}.npz", zone=np.packbits(zz.reshape(-1)))
        route[c]["zone_frac"] = round(float(zs.mean()), 3)
        route[c]["zone_from"] = how
        v = np.load(O / "rose" / f"{c}__s42.npz")["v"]
        d = O / "inputs" / c
        d.mkdir(parents=True, exist_ok=True)
        r66.write(d / "none.mp4", r66.rs(v, 960, 544), 24.0, "10")
        if not (d / "src.mp4").exists():
            os.symlink(d / "none.mp4", d / "src.mp4")
        # amendment (before any H3 output; the round-56 caption still names the tower and the
        # layer text prescribes motion): static round-84-style caption of the ROSE frame 8, no motion words
        cap = O / "prompts" / f"{c}.txt"
        (d / "prompt.txt").write_text(cap.read_text() if cap.exists() else (r56.O / "inputs_L" / c / "prompt.txt").read_text())
        json.dump({"pair": c, "t_e": 0, "frames": 96, "arm": "r97 Z render", "kind": "remove"}, open(d / "meta.json", "w"))
        print(c, route[c], flush=True)
    json.dump(route, open(O / "route.json", "w"), indent=1)


def assemble():
    from PIL import Image
    route = json.load(open(O / "route.json"))
    (O / "Z").mkdir(parents=True, exist_ok=True)
    for c in clips():
        for s in SEEDS:
            dst = O / "Z" / f"{c}__s{s}.npz"
            if dst.exists():
                continue
            if route[c]["route"] == "render":
                g = np.load(O / "h3_Z" / f"{c}__f1_s{s}.npz")["gen"]
            else:
                v = np.load(O / "rose" / f"{c}__s{s}.npz")["v"]
                g = np.stack([np.asarray(Image.fromarray(f).resize((640, 360), Image.BILINEAR)) for f in v])
            np.savez_compressed(dst, gen=g[:96], native_frames=96)
    print("assembled", len(list((O / "Z").glob("*.npz"))), flush=True)


def path(c, m, s):
    import r56
    if m == "Z":
        return O / "Z" / f"{c}__s{s}.npz"
    return r56.O / ("void" if m == "VOID" else f"h3_{m}") / (f"{c}__s{s}.npz" if m == "VOID" else f"{c}__f1_s{s}.npz")


def sheets():
    """round-56 sheets, arms VOID / L (round 56) / Z, 3 seeds each, shuffled under A-I (key rng 9797, opened after labels)"""
    from PIL import Image, ImageDraw
    import r56
    import r56_sheets as S
    rng = random.Random(9797)
    key = {}
    for c in clips():
        cl = [(m, s) for m in ("VOID", "L", "Z") for s in SEEDS]
        rng.shuffle(cl)
        key[c] = {chr(65 + j): f"{m}_s{s}" for j, (m, s) in enumerate(cl)}
    kp = O / "blind_key.json"
    if not kp.exists():
        json.dump(key, open(kp, "w"), indent=1)
    (O / "blind").mkdir(exist_ok=True)
    for c in clips():
        end = S.END.get(c, 95)
        rows = [S.row(r56.src(c), f"{c} ORIGINAL", end)]
        for L in sorted(key[c]):
            m, s = key[c][L].split("_s")
            rows.append(S.row(np.load(path(c, m, s))["gen"], L, end))
        t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill(f"expected: {S.O[c]}  (frames 0..{end} of 96, 24 fps)", 200),
                                         fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(O / "blind" / f"sheet_{c}.jpg", quality=82)
        print("sheet", c, flush=True)


def fid():
    import cv2
    import r56
    out = {}
    for c in clips():
        _, keep, _ = masks(c)
        src = r56.src(c)
        sm = np.stack([cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) for f in src]).astype(np.float32)
        kp = np.stack([cv2.resize(k.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0 for k in keep])
        for m in ("VOID", "L", "Z"):
            ps = []
            for s in SEEDS:
                g = np.load(path(c, m, s))["gen"][:96].astype(np.float32)
                err = ((g - sm) ** 2).mean(-1)[kp]
                ps.append(float(10 * np.log10(255.0 ** 2 / max(err.mean(), 1e-6))))
            out.setdefault(c, {})[m] = round(float(np.mean(ps)), 2)
        print(c, out[c], flush=True)
    out["mean"] = {m: round(float(np.mean([out[c][m] for c in clips()])), 2) for m in ("VOID", "L", "Z")}
    json.dump(out, open(O / "fid.json", "w"), indent=1)
    print(out["mean"], flush=True)


def capframes():
    from PIL import Image
    (O / "frames").mkdir(parents=True, exist_ok=True)
    route = json.load(open(O / "route.json"))
    for c in clips():
        if route[c]["route"] == "render":
            v = np.load(O / "rose" / f"{c}__s42.npz")["v"]
            Image.fromarray(v[8]).resize((960, 544)).save(O / "frames" / f"{c}.jpg", quality=95)
    print("capframes", len(list((O / "frames").glob("*.jpg"))), flush=True)


if __name__ == "__main__":
    {"capframes": capframes, "prep": prep, "remove": remove, "inputs": inputs, "assemble": assemble, "sheets": sheets, "fid": fid}[sys.argv[1]]()
