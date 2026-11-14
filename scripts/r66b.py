"""Round 66b: our rendering against VideoPhysEdit (VPE), with VPE's motion and OUR appearance channel.
Round 66 re-rendered VPE's own 432p frames; that is not our pipeline. Here the path comes from VPE (per-object masks
tracked in its output), the appearance from the source at native resolution:
  P0   no generation: source outside the edit region; inside it a clean plate of the source (masked temporal median)
       plus every object pasted from the source frame whose mask best matches its pose in VPE (centre-aligned IoU),
       moved to VPE's position. Inserted objects (no source) take VPE's pixels (tone-matched).
  P40  P0 refined by H3 inside the object-sized region: round-55d mechanism, cond = inject = P0, sigma 0.40, 50 steps.
  V    VPE as published, upsampled to the eval grid.
Eval grid 1280x720 (what a viewer sees next to the source); V's own grid as a secondary metric.
Subcommands:
  frames  (cosmos25)  -> runs/r66b/frames/<id>/{S,V}/%05d.jpg (1280x720), seeds.json
  seg     (void env)  -> runs/r66b/masks/<id>_{S,V}.npz  (SAM2.1 video predictor, box seeds; packed 720p per object)
  build   (cosmos25)  -> runs/r66b/inputs/<id>/{none.mp4, src.mp4, prompt.txt, meta.json}, zones/<id>.npz, P0
  evalgrid / metrics / sheets / unblind (cosmos25)"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
O = R / "runs" / __import__("os").environ.get("R66_OUT", "r66b")  # 66c: R66_OUT=r66c
SO = R / "runs/r66b"  # shared: frames, masks, seeds, remover backgrounds
BG = __import__("os").environ.get("R66_BG", "plate")  # 66c: remover
KEEP_SAME = __import__("os").environ.get("R66_KEEP_SAME", "0") == "1"  # 66c pilot amendment
FIX66D = __import__("os").environ.get("R66_FIX66D", "0") == "1"  # 66d: donor visibility, rotation gate, soft shadows
FIX66E = __import__("os").environ.get("R66_FIX66E", "0") == "1"  # 66e: amodal fill of kept static bodies
REMOVER = __import__("os").environ.get("R66_REMOVER", "minimax")  # 66e: rose
FIX66F = __import__("os").environ.get("R66_FIX66F", "0") == "1"  # 66f: static-shadow removal, donor speed match


def deshadow(Bt, ch, kept):
    """66f: shadows baked into the background (a static body's own shadow is in the median plate, so the plate test
    cannot see it). At 320x180: reference = morphological closing of the luminance (41 px ~ 164 px full res), blurred;
    shadow candidates = 0.45 < L / ref < 0.9 with the chromaticity kept (|chroma - blurred chroma| < 0.05; a black
    object is darker than 0.45 and is left alone); only components touching a changed body's source mask (dilated) and
    not touching a kept body. Those pixels are relit by ref / L (smoothed). -> (gain 720p, mask 720p)"""
    import cv2
    sm = cv2.resize(Bt.astype(np.float32), (320, 180), interpolation=cv2.INTER_AREA)
    L = sm.mean(-1) + 1.0
    ref = cv2.GaussianBlur(cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))), (0, 0), 5)
    ref = np.maximum(ref, L)
    r = L / ref
    chrom = sm / (sm.sum(-1, keepdims=True) + 3.0)
    chr_ref = cv2.GaussianBlur(chrom, (0, 0), 8)
    cand = (r < 0.9) & (r > 0.45) & (np.abs(chrom - chr_ref).max(-1) < 0.05)
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    chs = cv2.dilate(cv2.resize(ch.astype(np.uint8), (320, 180), interpolation=cv2.INTER_NEAREST), k5) > 0
    kps = cv2.dilate(cv2.resize(kept.astype(np.uint8), (320, 180), interpolation=cv2.INTER_NEAREST), k5) > 0
    n, lab = cv2.connectedComponents(cand)
    keep = np.zeros(cand.shape, bool)
    for c in range(1, n):
        cm = lab == c
        if (cm & chs).any() and not (cm & kps).any():
            keep |= cm
    g = np.where(keep, ref / L, 1.0).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    return (cv2.resize(g, (Bt.shape[1], Bt.shape[0]), interpolation=cv2.INTER_LINEAR),
            cv2.resize(keep.astype(np.uint8), (Bt.shape[1], Bt.shape[0]), interpolation=cv2.INTER_NEAREST) > 0)
W, Hh = 1280, 720
ARMS = tuple(__import__("os").environ.get("R66_ARMS", "V,P0,P40").split(","))  # 66d/66e: V,P0


def r66():
    import r66 as m
    return m


def ids_all():
    m = r66()
    return [x[0] for x in m.MAIN], [x[0] for x in m.PILOT]


def pack(m):
    return np.packbits(m.astype(bool)), np.array(m.shape)


def unpack(f, k):
    return np.unpackbits(f[k])[: int(np.prod(f[k + "_shape"]))].reshape(f[k + "_shape"]).astype(bool)


# ---------------------------------------------------------------- frames (CPU)
def frames(ids):
    import cv2
    from PIL import Image
    m = r66()
    seeds = json.load(open(SO / "seeds.json")) if (SO / "seeds.json").exists() else {}
    for i in ids:
        it = m.ITEMS[i]
        _, sc, kind, vp, t_e, obj = it
        S, V, fps = m.load_pair(it)
        Vm = m.load_pair(it, True)[1]
        S7, V7, Vm7 = m.rs(S, W, Hh), m.rs(V, W, Hh), m.rs(Vm, W, Hh)
        for nm, X in (("S", S7), ("V", V7)):
            d = SO / "frames" / i / nm
            d.mkdir(parents=True, exist_ok=True)
            for t, f in enumerate(X):
                Image.fromarray(f).save(d / f"{t:05d}.jpg", quality=95)
        np.save(SO / "frames" / i / "Vm7.npy", Vm7)
        objs = [o["id"] for o in m.demo()[sc]["objects"]]
        boxes = {}
        for o in objs:
            p = m.polygons(sc, o, 1, W, Hh)[0]
            boxes[o] = [int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max())]
        vseed = {o: b for o, b in boxes.items() if not (kind == "remove" and o == obj and t_e == 0)}
        if kind == "insert":  # the inserted object: largest blob of |V - S| at frame 0 (tone-matched V)
            d = np.abs(cv2.GaussianBlur(Vm7[0].astype(np.float32), (0, 0), 2) - cv2.GaussianBlur(S7[0].astype(np.float32), (0, 0), 2)).max(-1) > 30
            n, lab, st, _ = cv2.connectedComponentsWithStats(d.astype(np.uint8))
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            x, y, w, h = st[k, :4]
            vseed["inserted"] = [int(x), int(y), int(x + w), int(y + h)]
        seeds[i] = {"S": boxes, "V": vseed, "t_e": t_e, "kind": kind, "obj": obj, "T": len(S), "fps": fps}
        print(i, seeds[i], flush=True)
    json.dump(seeds, open(SO / "seeds.json", "w"), indent=1)


# ---------------------------------------------------------------- seg (GPU, SAM2.1)
def seg(ids):
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    pred = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", str(R / "weights/sam2.1/sam2.1_hiera_large.pt"), device="cuda")
    seeds = json.load(open(SO / "seeds.json"))
    for i in ids:
        s = seeds[i]
        for nm in ("S", "V"):
            out = SO / "masks" / f"{i}_{nm}.npz"
            if out.exists():
                continue
            T = s["T"]
            ms = {o: np.zeros((T, Hh, W), bool) for o in s[nm]}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = pred.init_state(video_path=str(SO / "frames" / i / nm), offload_video_to_cpu=True, offload_state_to_cpu=True)
                names = sorted(s[nm])
                for k, o in enumerate(names, 1):
                    pred.add_new_points_or_box(inference_state=st, frame_idx=0, obj_id=k, box=np.array(s[nm][o], np.float32))
                for fidx, oids, logits in pred.propagate_in_video(st):
                    for j, oid in enumerate(oids):
                        ms[names[int(oid) - 1]][fidx] = (logits[j] > 0).cpu().numpy().squeeze()
                pred.reset_state(st)
            if nm == "V" and s["kind"] == "remove" and s["obj"] in ms:  # the removed object does not exist after t_e
                ms[s["obj"]][s["t_e"]:] = False
            d = {}
            for o, mm in ms.items():
                d[o], d[o + "_shape"] = pack(mm)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **d)
            print(i, nm, {o: int(mm.sum() / max(1, T)) for o, mm in ms.items()}, flush=True)


# ---------------------------------------------------------------- build (CPU)
def load_masks(i, nm):
    f = np.load(SO / "masks" / f"{i}_{nm}.npz")
    return {k: unpack(f, k) for k in f.files if not k.endswith("_shape")}


def canvas(m, c, half=200):
    """mask m (H x W) centred at c into a (2*half/2)^2 canvas at half resolution"""
    import cv2
    out = np.zeros((2 * half, 2 * half), bool)
    ys, xs = np.nonzero(m)
    y0, x0 = int(round(c[1])) - half, int(round(c[0])) - half
    sel = (ys - y0 >= 0) & (ys - y0 < 2 * half) & (xs - x0 >= 0) & (xs - x0 < 2 * half)
    out[ys[sel] - y0, xs[sel] - x0] = True
    return cv2.resize(out.astype(np.uint8), (half, half), interpolation=cv2.INTER_AREA) > 0


def plate(S7, cov):
    """masked temporal median of the source (row chunks); pixels uncovered in < 3 frames are inpainted"""
    import cv2
    T = len(S7)
    B = np.zeros(S7.shape[1:], np.uint8)
    for y0 in range(0, Hh, 90):
        X = S7[:, y0:y0 + 90].astype(np.float32)
        X[cov[:, y0:y0 + 90]] = np.nan
        with np.errstate(all="ignore"):
            med = np.nanmedian(X, axis=0)
        B[y0:y0 + 90] = np.nan_to_num(med).round().clip(0, 255).astype(np.uint8)
    few = (~cov).sum(0) < 3
    if few.any():
        B = cv2.inpaint(B, few.astype(np.uint8), 7, cv2.INPAINT_TELEA)
    return B, few


def build(ids):
    """Pilot amendment (2026-11-13, before any main-sample build): (1) the plate excludes the objects' cast shadows
    (two passes: pixels within 101 px of an object that differ from the first plate by > 12 after a blur count as
    covered); (2) the edit region also replaces the source objects' shadows with the plate; (3) each pasted object
    carries its donor frame's shadow as a darkening ratio S[u] / plate within 101 px of the donor mask, shifted with
    it; (4) the pose match also searches in-plane rotations of the donor mask (-60..60 deg, step 5)."""
    import cv2
    m = r66()
    seeds = json.load(open(SO / "seeds.json"))
    rep = json.load(open(O / "build.json")) if (O / "build.json").exists() else {}
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k101 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ANG = list(range(-60, 61, 5))
    for i in ids:
        s = seeds[i]
        it = m.ITEMS[i]
        T, t_e, fps = s["T"], s["t_e"], s["fps"]
        S, _, _ = m.load_pair(it)
        S7 = m.rs(S, W, Hh)
        Vm7 = np.load(SO / "frames" / i / "Vm7.npy")
        MS, MV = load_masks(i, "S"), load_masks(i, "V")
        objS = np.zeros((T, Hh, W), bool)
        for mm in MS.values():
            objS |= mm
        near = np.stack([cv2.dilate(c.astype(np.uint8), k101) > 0 for c in objS])
        cov = np.stack([cv2.dilate(c.astype(np.uint8), k25) > 0 for c in objS])
        B0, _ = plate(S7, cov)
        bB0 = cv2.GaussianBlur(B0.astype(np.float32), (0, 0), 2)
        shad = np.stack([(((np.abs(cv2.GaussianBlur(S7[t].astype(np.float32), (0, 0), 2) - bB0).max(-1) > 12) | (FIX66D & ((bB0.mean(-1) - cv2.GaussianBlur(S7[t].astype(np.float32), (0, 0), 3).mean(-1)) > 6))) & near[t]) for t in range(T)])
        cov = cov | np.stack([cv2.dilate(c.astype(np.uint8), k3) > 0 for c in shad])
        B, never = plate(S7, cov)
        bB = cv2.GaussianBlur(B.astype(np.float32), (0, 0), 2)
        if BG == "remover":  # round 66c: MiniMax-Remover background of the source (all objects + shadows removed)
            Bg = m.rs(m.read(SO / __import__("os").environ.get("R66_BGDIR", "bg") / f"{i}.mp4")[0][:T], W, Hh)
        elif BG == "hybrid":  # 66e amendment 2: real background (the plate) wherever it was ever seen; remover only where never
            Br = m.rs(m.read(SO / __import__("os").environ.get("R66_BGDIR", "bg") / f"{i}.mp4")[0][:T], W, Hh).astype(np.float32)
            wn = cv2.GaussianBlur(cv2.dilate(never.astype(np.uint8), k3).astype(np.float32), (0, 0), 3)[None, ..., None]
            Bg = (wn * Br + (1 - wn) * B[None].astype(np.float32)).round().clip(0, 255).astype(np.uint8)
        else:
            Bg = np.broadcast_to(B, S7.shape)
        cS = {o: [np.array(np.nonzero(mm[t])[::-1]).mean(1) if mm[t].sum() > 30 else None for t in range(T)] for o, mm in MS.items()}
        cV = {o: [np.array(np.nonzero(mm[t])[::-1]).mean(1) if mm[t].sum() > 30 else None for t in range(T)] for o, mm in MV.items()}

        def spd(c, u):
            a_, b_ = c[max(u - 1, 0)], c[min(u + 1, len(c) - 1)]
            return float(np.linalg.norm(b_ - a_) / 2) if a_ is not None and b_ is not None else 0.0
        cache = {}

        def cand_canvas(o, u, ang):
            k = (o, u, ang)
            if k not in cache:
                c = canvas(MS[o][u], cS[o][u])
                if ang:
                    R2 = cv2.getRotationMatrix2D((c.shape[1] / 2, c.shape[0] / 2), ang, 1.0)
                    c = cv2.warpAffine(c.astype(np.uint8), R2, c.shape[::-1], flags=cv2.INTER_NEAREST) > 0
                cache[k] = c
            return cache[k]
        out = S7.copy()
        zone = np.zeros((T, Hh, W), bool)
        donors = {}
        for t in range(t_e, T):
            # 66c pilot amendment: an object whose VPE mask matches its source mask at this frame (IoU > 0.9) is left as
            # the source (not erased, not pasted); only changed / removed / inserted objects are composited
            same = {o for o in MV if o in MS and MV[o][t].sum() > 30 and
                    (MV[o][t] & MS[o][t]).sum() / max(1, (MV[o][t] | MS[o][t]).sum()) > 0.9} if KEEP_SAME else set()
            covV = np.zeros((Hh, W), bool)
            for o, mm in MV.items():
                if o not in same:
                    covV |= mm[t]
            chS = np.zeros((Hh, W), bool)
            for o, mm in MS.items():
                if o not in same:
                    chS |= mm[t]
            near_ch = cv2.dilate(chS.astype(np.uint8), k101) > 0 if KEEP_SAME else near[t]
            shad_t = ((np.abs(cv2.GaussianBlur(S7[t].astype(np.float32), (0, 0), 2) - bB).max(-1) > 12) | (FIX66D & ((bB.mean(-1) - cv2.GaussianBlur(S7[t].astype(np.float32), (0, 0), 3).mean(-1)) > 6))) & near_ch
            reg = (cv2.dilate(chS.astype(np.uint8), k25) > 0) | (cv2.dilate(shad_t.astype(np.uint8), k25 if FIX66E else k3) > 0) | \
                  (cv2.dilate(covV.astype(np.uint8), k25) > 0)
            gain_t = None
            if FIX66F:
                kept = np.zeros((Hh, W), bool)
                for o in same:
                    kept |= MS[o][t]
                gain_t, ds_t = deshadow(Bg[t], chS, kept)
                reg |= cv2.dilate(ds_t.astype(np.uint8), k25) > 0
            for o in same:  # keep unchanged objects (and their own pixels) exactly as the source
                reg &= ~(cv2.dilate(MS[o][t].astype(np.uint8), k3) > 0)
            # 66e amendment 3: a real soft penumbra extends past the detected shadow; wider shadow region, wider feather
            a = cv2.GaussianBlur(reg.astype(np.float32), (0, 0), 7 if FIX66E else 3)[..., None]
            if FIX66E:
                for o in same:
                    a[cv2.dilate(MS[o][t].astype(np.uint8), k3) > 0] = 0.0
            # (5) exposure: the plate is gain-matched per channel to this frame on a ring just outside the region
            ring = (cv2.dilate(reg.astype(np.uint8), k25) > 0) & ~reg & ~near[t]
            Bt = Bg[t].astype(np.float32)
            if gain_t is not None:
                Bt = (Bt * gain_t[..., None]).clip(0, 255)
            if ring.sum() > 200:
                g = (S7[t][ring].astype(np.float32).mean(0) + 1) / (Bt[ring].mean(0) + 1)
                Bt = (Bt * g.clip(0.8, 1.25)).clip(0, 255)
            fr = (a * Bt + (1 - a) * S7[t]).astype(np.float32)
            if FIX66E:
                # 66e: a kept body occluded at t by a body that changes (the ball resting on the box) has no pixels
                # under the occluder, so the background showed through as a bite. Fill the hidden part from the frame
                # where the body's mask contains its visible part at t (same pose) and is largest.
                for o in same:
                    vis = MS[o][t]
                    if vis.sum() <= 30:
                        continue
                    us = [u for u in range(T) if MS[o][u].sum() > 30 and (MS[o][u] & vis).sum() / vis.sum() > 0.95]
                    if not us:
                        continue
                    u = max(us, key=lambda q: MS[o][q].sum())
                    if u == t or (MS[o][u] & ~vis).sum() <= 30:
                        continue
                    # amendment 2: the whole body from u, so a changed body's shadow on its visible part goes too
                    hid = cv2.erode(MS[o][u].astype(np.uint8), k3) > 0
                    al = cv2.GaussianBlur(hid.astype(np.float32), (0, 0), 1.2)[..., None]
                    fr = al * S7[u].astype(np.float32) + (1 - al) * fr
                    donors.setdefault(f"{o}_amodal", []).append((t, u, round(float(hid.sum()), 0), 0))
            order = sorted(MV, key=lambda o: (np.nonzero(MV[o][t])[0].max() if MV[o][t].any() else -1))
            sprites = []
            for o in order:
                mv = MV[o][t]
                if mv.sum() <= 30 or o in same:
                    continue
                cv_ = np.array(np.nonzero(mv)[::-1]).mean(1)
                if o in MS:
                    cand = [u for u in range(T) if cS[o][u] is not None]
                    cvv = canvas(mv, cv_)
                    best, bu, ba = -1.0, None, 0
                    scores = []
                    for u in cand:
                        for ang in (ANG if True else [0]):
                            cu = cand_canvas(o, u, ang)
                            sc_ = (cvv & cu).sum() / max(1, (cvv | cu).sum())
                            scores.append((sc_, u, ang))
                            if sc_ > best + 1e-9:
                                best, bu, ba = sc_, u, ang
                    if FIX66D:
                        # 66d: (b) rotate only when it beats the best unrotated pose by > 0.05;
                        # (a) among near-best poses (within 0.03) take the most visible donor (largest source mask),
                        # so an object occluded in the current frame is not pasted with a bite missing
                        b0 = max((s for s in scores if s[2] == 0), default=(-1.0, None, 0))
                        if b0[1] is not None and best <= b0[0] + 0.05:
                            pool_ = [s for s in scores if s[2] == 0 and s[0] >= b0[0] - 0.03]
                        else:
                            pool_ = [s for s in scores if s[2] == ba and s[0] >= best - 0.03]
                        _, bu, ba = max(pool_, key=lambda s: (MS[o][s[1]].sum(), s[0]))
                        if FIX66F:
                            # 66f: among visible donors (>= 90 % of the most visible), match the object's speed in V,
                            # so a fast-rolling donor's motion blur is not pasted onto a slow ball (and vice versa)
                            amax = max(MS[o][s[1]].sum() for s in pool_)
                            vis_ = [s for s in pool_ if MS[o][s[1]].sum() >= 0.9 * amax]
                            spv = spd(cV[o], t)
                            _, bu, ba = min(vis_, key=lambda s: (abs(spd(cS[o], s[1]) - spv), -s[0]))
                    elif t in cand:
                        cu = cand_canvas(o, t, 0)
                        s0 = (cvv & cu).sum() / max(1, (cvv | cu).sum())
                        if s0 >= best - 0.02:
                            bu, ba = t, 0
                    u = bu
                    # donor layers in the donor frame: object pixels, mask, shadow ratio near it
                    dm = MS[o][u].astype(np.uint8)
                    img = S7[u].astype(np.float32)
                    nb = (cv2.dilate(dm, k101) > 0) & ~objS[u]
                    ratio = np.ones((Hh, W), np.float32)
                    Bu = np.maximum(Bg[u].astype(np.float32), 1.0)
                    rr = (cv2.GaussianBlur(S7[u].astype(np.float32), (0, 0), 1.5).mean(-1) / Bu.mean(-1)).clip(0.15, 1.0)
                    if FIX66E:
                        # amendment 3: divide out the donor frame's exposure (median ratio away from every object), and
                        # fade the darkening to zero 50 px from the donor mask instead of cutting it at 101 px
                        far = ~near[u]
                        gu = float(np.median(rr[far])) if far.sum() > 500 else 1.0
                        rr = (rr / max(gu, 0.5)).clip(0.15, 1.0)
                        dist = cv2.distanceTransform((1 - dm).astype(np.uint8), cv2.DIST_L2, 5)
                        dk = np.clip(1.0 - rr, 0, 1)
                        dk[dk < 0.04] = 0
                        rr = 1.0 - dk * np.clip(1.0 - dist / 50.0, 0, 1)
                    else:
                        rr = np.where(rr < 0.93, rr, 1.0)  # only real darkening counts as shadow
                    ratio[nb] = rr[nb]
                    ratio = cv2.GaussianBlur(ratio, (0, 0), 2)
                    c0 = cS[o][u]
                    # rotate about the donor centroid by ba, then translate to V's centroid
                    Mr = cv2.getRotationMatrix2D((float(c0[0]), float(c0[1])), ba, 1.0)
                    Mr[:, 2] += cv_ - c0
                    donors.setdefault(o, []).append((t, u, round(float(best), 3), ba))
                else:  # inserted object: VPE's pixels (tone-matched), no source exists
                    dm, img, ratio = mv.astype(np.uint8), Vm7[t].astype(np.float32), np.ones((Hh, W), np.float32)
                    Mr = np.float32([[1, 0, 0], [0, 1, 0]])
                dm2 = cv2.warpAffine(cv2.erode(dm, k3), Mr, (W, Hh), flags=cv2.INTER_NEAREST)
                im2 = cv2.warpAffine(img, Mr, (W, Hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                ra2 = cv2.warpAffine(ratio, Mr, (W, Hh), flags=cv2.INTER_LINEAR, borderValue=1.0)
                sprites.append((dm2, im2))
                fr = fr * ra2[..., None]  # shadows first, under every object
            for dm2, im2 in sprites:
                al = cv2.GaussianBlur(dm2.astype(np.float32), (0, 0), 1.2)[..., None]
                fr = al * im2 + (1 - al) * fr
            out[t] = fr.round().clip(0, 255).astype(np.uint8)
            zone[t] = reg | (cv2.dilate((np.abs(fr - S7[t]).max(-1) > 6).astype(np.uint8), k3) > 0)
        o = O / "inputs" / i
        m.write(o / "none.mp4", out, fps)
        m.write(o / "src.mp4", out, fps)
        (o / "prompt.txt").write_text(m.caption(it) + "\n")
        (O / "zones").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(zone), shape=np.array(zone.shape))
        (O / "h3_P0").mkdir(parents=True, exist_ok=True)
        m.write(O / "h3_P0" / f"{i}.mp4", out, fps, "10")
        meta = {"id": i, "scene": it[1], "kind": it[2], "t_e": t_e, "T": T, "fps": fps, "caption": m.caption(it),
                "zone_frac_mean": round(float(zone[t_e:].mean()), 4), "never_uncovered_frac": round(float(never.mean()), 4),
                "donor_iou_median": {k: float(np.median([x[2] for x in v])) for k, v in donors.items()},
                "donor_same_frame": {k: round(float(np.mean([x[0] == x[1] for x in v])), 3) for k, v in donors.items()}}
        json.dump(meta, open(o / "meta.json", "w"), indent=1)
        rep[i] = meta
        print(json.dumps(meta), flush=True)
    json.dump(rep, open(O / "build.json", "w"), indent=1)


def remove(ids):
    """Round 66c: MiniMax-Remover on the SOURCE with every object (and its shadow, as found against the median plate)
    masked, round-57 settings (832x480, 12 steps, dilation iterations 6, seed 42); frames padded with the last frame to
    4k+1. -> SO/bg/<id>.mp4 at 832x480 (upsampled to 1280x720 at build time)."""
    import cv2
    import torch
    from PIL import Image
    m = r66()
    REPO = R / "third_party/MiniMax-Remover"
    WTS = R / "weights/minimax-remover"
    if REMOVER != "rose":
        sys.path.insert(0, str(REPO))
        from diffusers.models import AutoencoderKLWan
        from diffusers.schedulers import UniPCMultistepScheduler
        from pipeline_minimax_remover import Minimax_Remover_Pipeline
        from transformer_minimax_remover import Transformer3DModel
    if REMOVER == "rose":  # 66e: ROSE (removes objects with their shadows), same mask, 16n+1 frames, 480x832, seed 42
        import r67_rose as RO
        pipe = RO.build()
        from rose.utils.utils import get_video_and_mask
    else:
        pipe = Minimax_Remover_Pipeline(transformer=Transformer3DModel.from_pretrained(str(WTS / "transformer"), torch_dtype=torch.float16),
                                        vae=AutoencoderKLWan.from_pretrained(str(WTS / "vae"), torch_dtype=torch.float16),
                                        scheduler=UniPCMultistepScheduler.from_pretrained(str(WTS / "scheduler"))).to("cuda")
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k101 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for i in ids:
        dst = SO / __import__("os").environ.get("R66_BGDIR", "bg") / f"{i}.mp4"
        if dst.exists():
            continue
        S, _, fps = m.load_pair(m.ITEMS[i])
        S7 = m.rs(S, W, Hh)
        T = len(S7)
        objS = np.zeros((T, Hh, W), bool)
        for mm in load_masks(i, "S").values():
            objS |= mm
        near = np.stack([cv2.dilate(c.astype(np.uint8), k101) > 0 for c in objS])
        cov = np.stack([cv2.dilate(c.astype(np.uint8), k25) > 0 for c in objS])
        B0, _ = plate(S7, cov)
        bB0 = cv2.GaussianBlur(B0.astype(np.float32), (0, 0), 2)
        msk = np.stack([cov[t] | ((cv2.dilate((((np.abs(cv2.GaussianBlur(S7[t].astype(np.float32), (0, 0), 2) - bB0).max(-1) > 12) | (FIX66D & ((bB0.mean(-1) - cv2.GaussianBlur(S7[t].astype(np.float32), (0, 0), 3).mean(-1)) > 6)))
                                                 & near[t]).astype(np.uint8), k3) > 0)) for t in range(T)])
        if REMOVER == "rose":
            NF = ((T - 1 + 15) // 16) * 16 + 1
            idx = [min(t, T - 1) for t in range(NF)]
            fr_ = [np.asarray(Image.fromarray(S7[k]).resize((832, 480), Image.BICUBIC)) for k in idx]
            mk_ = [np.asarray(Image.fromarray(msk[k].astype(np.uint8) * 255).resize((832, 480), Image.NEAREST)) for k in idx]
            vid_t, mask_t, _, _ = get_video_and_mask(input_video_path=fr_, video_length=NF, sample_size=[480, 832], input_mask_path=mk_)
            with torch.no_grad():
                res = pipe(prompt="", video=vid_t, mask_video=mask_t, num_frames=NF, num_inference_steps=50,
                           generator=torch.Generator("cuda").manual_seed(42)).videos
            vid = RO.to_thwc(res)[:T]
            dst.parent.mkdir(parents=True, exist_ok=True)
            m.write(dst, vid, fps, "10")
            print(i, "bg rose", vid.shape, "mask frac", round(float(msk.mean()), 3), flush=True)
            continue
        NF = ((T - 1 + 3) // 4) * 4 + 1
        idx = [min(t, T - 1) for t in range(NF)]
        img = torch.from_numpy(np.stack([np.asarray(Image.fromarray(S7[k]).resize((832, 480), Image.BICUBIC)) for k in idx])).float() / 127.5 - 1.0
        mk = torch.from_numpy(np.stack([np.asarray(Image.fromarray(msk[k].astype(np.uint8) * 255).resize((832, 480), Image.NEAREST)) > 127
                                        for k in idx])[..., None].astype(np.float32))
        out = pipe(images=img, masks=mk, num_frames=NF, height=480, width=832, num_inference_steps=12,
                   generator=torch.Generator("cuda").manual_seed(42), iterations=6).frames[0]
        vid = (np.asarray(out)[:T] * 255).round().clip(0, 255).astype(np.uint8)
        m.write(dst, vid, fps, "10")
        print(i, "bg", vid.shape, "mask frac", round(float(msk.mean()), 3), flush=True)


def zone_load(i):
    f = np.load(O / "zones" / f"{i}.npz")
    return np.unpackbits(f["zone"])[: int(np.prod(f["shape"]))].reshape(f["shape"]).astype(bool)


# ---------------------------------------------------------------- eval (CPU)
def evalgrid(ids):
    m = r66()
    for i in ids:
        e = O / "eval" / i
        if (e / f"{ARMS[-1]}.mp4").exists():
            continue
        meta = json.load(open(O / "inputs" / i / "meta.json"))
        S, V, fps = m.load_pair(m.ITEMS[i])
        e.mkdir(parents=True, exist_ok=True)
        m.write(e / "S.mp4", m.rs(S, W, Hh), fps, "10")
        m.write(e / "V.mp4", m.rs(V, W, Hh), fps, "10")
        for a in [x for x in ARMS if x != "V"]:
            g, _ = m.read(O / f"h3_{a}" / f"{i}.mp4")
            m.write(e / f"{a}.mp4", m.rs(g[:meta["T"]], W, Hh) if g.shape[1:3] != (Hh, W) else g[:meta["T"]], fps, "10")
        print("evalgrid", i, flush=True)


def eval_load(i):
    m = r66()
    e = O / "eval" / i
    return {a: m.read(e / f"{a}.mp4")[0] for a in ("S",) + ARMS}


def metrics(ids):
    import cv2
    m = r66()
    res = {}
    for i in ids:
        meta = json.load(open(O / "inputs" / i / "meta.json"))
        v = eval_load(i)
        z = zone_load(i)
        S, t_e, T = v["S"].astype(np.float32), meta["t_e"], len(v["S"])
        vh, vw = m.load_pair(m.ITEMS[i])[1].shape[1:3]
        r = {}
        for a in ARMS:
            X = v[a].astype(np.float32)
            out = ~z[t_e:]
            mse = float(((X[t_e:] - S[t_e:]) ** 2).mean(-1)[out].mean())
            fr = [t for t in range(t_e, T) if z[t].sum() > 50]
            lv = [float(cv2.Laplacian(cv2.cvtColor(X[t].astype(np.uint8), cv2.COLOR_RGB2GRAY), cv2.CV_32F, ksize=3)[z[t]].var()) for t in fr]
            Xs = m.rs(X[fr].astype(np.uint8), vw, vh)  # secondary: V's own grid
            lvs = [float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_32F, ksize=3).var()) for f in Xs]
            fl = [float(np.abs(X[t + 1] - 2 * X[t] + X[t - 1]).mean(-1)[z[t]].mean()) for t in range(max(t_e, 1), T - 1) if z[t].sum() > 50]
            r[a] = {"psnr_out": round(10 * np.log10(255 ** 2 / max(mse, 1e-6)), 2), "sharp_zone_720": round(float(np.mean(lv)), 1),
                    "sharp_full_Vgrid": round(float(np.mean(lvs)), 1), "flicker_zone": round(float(np.mean(fl)), 3)}
        # motion agreement with V: per object, centroid of P0/P40 change vs V change is not separable; use the V-object
        # masks from seg: centroid distance between V's object mask and the same object's mask re-tracked is not run;
        # P0 places each object at V's centroid by construction, so report P40-vs-P0 zone PSNR as the drift measure.
        zz = z[t_e:]
        if "P40" not in ARMS:
            res[i] = r
            print(i, json.dumps(r), flush=True)
            continue
        d = float(((v["P40"][t_e:].astype(np.float32) - v["P0"][t_e:].astype(np.float32)) ** 2).mean(-1)[zz].mean())
        r["P40_vs_P0_zone_psnr"] = round(10 * np.log10(255 ** 2 / max(d, 1e-6)), 2)
        res[i] = r
        print(i, json.dumps(r), flush=True)
    json.dump(res, open(O / "metrics.json", "w"), indent=1)


def sheets(ids):
    import hashlib
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(int(__import__("os").environ.get("R66_RNG", "6667")))  # 66c: 6668
    order = list(rng.permutation(len(ids)))
    key = {}
    (O / "blind").mkdir(parents=True, exist_ok=True)
    for n, j in enumerate(order, 1):
        i = ids[j]
        meta = json.load(open(O / "inputs" / i / "meta.json"))
        v = eval_load(i)
        z = zone_load(i)
        T, t_e = len(v["S"]), meta["t_e"]
        h, w = v["S"].shape[1:3]
        perm = rng.permutation(len(ARMS))
        lab = {"ABC"[k]: ARMS[p] for k, p in enumerate(perm)}
        LET = "ABC"[:len(ARMS)]
        key[f"{n:02d}"] = {"id": i, **lab}
        ys, xs = np.nonzero(z[t_e:].any(0))
        cw = max((xs.max() - xs.min()) * 1.3, (ys.max() - ys.min()) * 1.3 * 16 / 9, 0.3 * w)
        cw = min(cw, w)
        chh = min(cw * 9 / 16, h)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        X0 = int(np.clip(cx - cw / 2, 0, w - cw))
        Y0 = int(np.clip(cy - chh / 2, 0, h - chh))
        box = (X0, Y0, X0 + int(cw), Y0 + int(chh))
        for kind, tsel, tw in (("crop", np.linspace(t_e, T - 1, 6).round().astype(int), 320),
                               ("full", np.linspace(t_e, T - 1, 4).round().astype(int)[1:], 640)):
            th = tw * 9 // 16
            im = Image.new("RGB", (24 + tw * len(tsel), 18 + (1 + len(ARMS)) * (th + 4)), "black")
            d = ImageDraw.Draw(im)
            d.text((4, 3), f"sheet {n:02d} {kind}  frames {[int(t) for t in tsel]}  (T {T}, edit frame {t_e}); row R = source (reference)", fill="white")
            rows = [("R", v["S"])] + [(L, v[lab[L]]) for L in LET]
            for r_, (L, X) in enumerate(rows):
                y = 18 + r_ * (th + 4)
                d.text((6, y + th // 2 - 6), L, fill="yellow")
                for c_, t in enumerate(tsel):
                    f = Image.fromarray(X[t])
                    f = f.crop(box) if kind == "crop" else f
                    im.paste(f.resize((tw, th), Image.LANCZOS), (24 + c_ * tw, y))
            im.save(O / "blind" / f"{n:02d}_{kind}.jpg", quality=93)
        print("sheet", n, flush=True)
    kp = O / "blind" / "key.json"
    json.dump(key, open(kp, "w"), indent=1)
    hs = hashlib.sha256(kp.read_bytes()).hexdigest()
    (O / "blind" / "key.sha256").write_text(hs + "  key.json\n")
    print("key sha256", hs)


def unblind(lfile, ofile, only=None):
    from scipy.stats import binomtest
    key = json.load(open(O / "blind" / "key.json"))
    if only:
        key = {n: v for n, v in key.items() if v["id"] in only}
    lab = {}
    for ln in open(O / lfile):
        ln = ln.split("#")[0].strip()
        if not ln:
            continue
        n, L, rank, mot, art = (ln.split() + ["none"])[:5]
        if n not in key:
            continue
        lab.setdefault(key[n]["id"], {})[key[n][L]] = {"rank": float(rank), "mot": mot, "art": art.split(",")}
    assert len(lab) == len(key) and all(len(x) == len(ARMS) for x in lab.values()), "incomplete labels"
    out = {"per_clip": lab, "pairs": {}, "arms": {}}
    for a in ARMS:
        arts = {}
        for x in lab.values():
            for t in x[a]["art"]:
                arts[t] = arts.get(t, 0) + 1
        out["arms"][a] = {"mean_rank": round(float(np.mean([x[a]["rank"] for x in lab.values()])), 2), "artifacts": arts,
                          "motion_dev": sum(x[a]["mot"] == "dev" for x in lab.values())}
    for a, b in [p for p in (("P0", "V"), ("P40", "V"), ("P40", "P0")) if p[0] in ARMS and p[1] in ARMS]:
        wv = sum(x[a]["rank"] < x[b]["rank"] for x in lab.values())
        lv = sum(x[a]["rank"] > x[b]["rank"] for x in lab.values())
        p = binomtest(wv, wv + lv, 0.5).pvalue if wv + lv else 1.0
        out["pairs"][f"{a}_vs_{b}"] = {"wins": wv, "losses": lv, "ties": len(lab) - wv - lv, "net": wv - lv, "sign_p": round(float(p), 4)}
    json.dump(out, open(O / ofile, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_clip"}, indent=1))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    main_ids, pilot_ids = ids_all()
    sel = args if args and args != ["main"] and args != ["pilot"] else (pilot_ids if args == ["pilot"] else main_ids)
    {"frames": frames, "seg": seg, "remove": remove, "build": build, "evalgrid": evalgrid, "metrics": metrics, "sheets": sheets}.get(cmd, lambda x: None)(sel)
    if cmd == "unblind":
        unblind(args[0], args[1])
