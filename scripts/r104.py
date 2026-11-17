"""Round 104: ONE edited video E per case,
used as both the condition (pinned outside the region) and the proxy (injected inside it). The old inputs were four
separately built videos (ROSE condition, ROSE all-bodies proxy background, pasted sprites, region box) whose leftovers
disagreed; every ghost traced to one of them (domino_4: the deleted domino's static cast shadow in the plate; air hockey:
the table erased from the proxy background; toy_car: ball pieces inside the car sprite).
E(t) for t >= t_e (frames before t_e = the source):
  start from the SOURCE frame (unchanged bodies, their shadows and the background stay pixel-exact), then
  1. deleted object (deletes): its mask (dilated 15 px) plus its shadow -> the background B; other bodies' masks are
     never painted over. B = clean plate (median over frames where no body is within 20 px); around the deleted object
     B is re-inpainted from farther away (Telea over its footprint dilated 81 px) wherever that is brighter than the
     plate (a static shadow baked into the plate);
  2. every body whose predicted path leaves its source path (> 8 px; the SET target, consequence movers): erased at
     its source position (mask dilated 15 px -> plate), then its sprite pasted at the predicted position: the source
     frame where it is nearest that position, its mask MINUS every other body's mask (no neighbour fragments).
  region = box around the movers' source and predicted paths (r60.zone_of rule) from t_e; none -> output = E.
  Bodies with no valid area anywhere (the air-hockey table track) are not bodies.
  build KIND IDS|all (cosmos25) -> runs/r104/inputs_<KIND>/<id>/{none.mp4 = src.mp4 = E, prompt.txt, meta.json},
                                  runs/r104/zones_<KIND>/<id>.npz, runs/r104/qa_<KIND>.json (residue in the footprint)
Design audit 11-15 (independent reviewer, each finding checked against the code): 2 a still target's cast shadow is in the
median plate -> ROSE removal of the same target as a second reference; 3 movers' own shadows erased with them; 4 masks in
tracker-invalid frames emptied; 5 no silent no-op deletes, static-detector SET targets get a box body, predicted-to-vanish
bodies are movers; 6 delete target from Qwen3-VL grounding of the instruction (r105), not the GT-derived oracle.json;
11 compose writes every benchmark case (unedited source when there is no output, counted); 13 movers edited only from 2
frames before they leave their source path."""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r104"
BM = R / "data/benchmarks/PCVE-RigidBench-full"
PRED = {"DELETE": ("runs/r92/pred", "runs/r93v/pred", "runs/r93s/pred"), "SET": ("runs/r106/pred",)}  # round 106: F4 waypoint plans (track-PES 0.416 vs F3+G1 0.189)
PROMPT = {"DELETE": ("runs/r95b/inputs_D95",), "SET": ("runs/r98s/inputs_QZp",)}  # round 105 prompt audit: all 92 QZ prompts prescribed motion; QZp = static captions
SUF = os.environ.get("R104_SUF", "")  # round 106: a variant build (other plans) in its own dirs
GROUND = json.load(open(R / "runs/r105/ground.json")) if (R / "runs/r105/ground.json").exists() else {}


def ids(kind):
    d = R / PROMPT[kind][0]
    return sorted(p.name for p in d.iterdir() if (p / "prompt.txt").exists())


def build_one(i, kind):
    import cv2
    import oracle_sprites as OS
    import r60
    import r66
    import r95
    import tracks as TR
    case, tgt = r95.load_case(i, kind)
    if case is None:
        return None
    if kind == "DELETE" and GROUND:  # audit 6: the target named by the VLM from the instruction, not oracle.json
        g = GROUND.get(i, {}).get("target")
        if g != tgt:
            print("  ground differs from oracle:", i, g, "vs", tgt, "-> skipped until re-predicted", flush=True)
            return None
    pf = next((R / p / f"{i}.npz" for p in (os.environ["R104_PRED"].split(",") if os.environ.get("R104_PRED") else PRED[kind]) if (R / p / f"{i}.npz").exists()), None)
    if pf is None:
        return None
    st = case["src_raw"]
    src, _ = r66.read(BM / case["e"]["source_video"])
    T = min(len(src), 96, case["T"])
    src = src[:T]
    t_e = case["t_e"]
    pz = np.load(pf)
    bodies = [n for n in st if n == tgt or (st[n]["area"] > 0).any()]
    M = {n: np.stack([cv2.resize(st[n]["mask"][t].astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST) for t in range(T)])
         for n in bodies}
    for n in bodies:  # audit 4: a mask that grabbed the table is emptied. Round 105 QA: the tracker's 3 %-of-frame rule
        # also zeroes the area of large real bodies (a falling domino), and emptying those left the body unerased
        # (fragments, duplicates); only masks far larger than the body's own typical size are emptied
        ar = M[n].reshape(T, -1).sum(1).astype(np.float64)
        ok = np.asarray(st[n]["area"][:T]) > 0
        med = np.median(ar[ok & (ar > 0)]) if (ok & (ar > 0)).any() else np.median(ar[ar > 0]) if (ar > 0).any() else 0
        bad = ar > 3.0 * med if med > 0 else ar > 0.05 * 720 * 1280
        M[n][bad] = 0
    if kind == "DELETE" and (tgt not in M or not M[tgt][t_e:].any()):  # audit 5: never a silent no-op delete
        print("  delete target has no mask:", i, tgt, flush=True)
        return None
    tset = case["inputs"].get(TR.INS, {}).get("target") if kind == "SET" else None
    if isinstance(tset, str) and tset not in M and tset in case["inputs"]:  # audit 5: a static-detector SET target
        stat = json.load(open(R / "runs/r85/static.json"))
        if stat.get(i, {}).get("box"):
            x0, y0, x1, y1 = (int(round(v)) for v in stat[i]["box"])
            M[tset] = np.zeros((T, 720, 1280), np.uint8)
            M[tset][:, y0:y1, x0:x1] = 1
            bodies.append(tset)
    U = {n: TR.fill(case["inputs"][n]["uv"])[:T] if n in case["inputs"] else TR.fill(st[n]["uv"])[:T] for n in bodies}
    k = lambda s: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    # background plate
    cover = np.zeros((T, 720, 1280), bool)
    for n in bodies:
        for t in range(T):
            cover[t] |= cv2.dilate(M[n][t], k(41)) > 0
    plate = OS.clean_plate(src, cover)
    # round 105 QA: where every frame is covered the plate is a guess (lighter than the real shaded floor); shadow
    # pixels are only painted where the plate saw the background (pale blotches next to the dominoes otherwise)
    reliable = ~(cv2.dilate(cover.all(0).astype(np.uint8), k(9)) > 0)
    pf2 = O / f"plates_{kind}" / f"{i}.npz"
    if os.environ.get("R104_PLATES"):  # pass 1: save the plate and the never-uncovered mask for the learned fill
        pf2.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pf2, plate=plate, never=np.packbits(cover.all(0)))
        return None
    if pf2.exists() and "filled" in np.load(pf2).files:  # pass 2: MiniMax-Remover's fill of the never-uncovered pixels
        plate = np.load(pf2)["filled"]
    # pilot 2: inpainting a band around the deleted object (Telea) painted wedges and discs and erased the scene's own
    # shadows. The plate is the reference instead: per frame, the deleted object's shadow = pixels near it (81 px)
    # darker than the plate by > 12, in components touching its mask; a moving object's shadow is absent from the
    # median plate, the scene's static shadows are in it (so they are never removed).
    foot = tgt if (kind == "DELETE" and tgt in M) else None
    plate_l = plate.astype(np.float32).mean(-1)
    shadow_px = 0
    # audit 2: a target that sits still has its cast shadow in the median plate, so "darker than the plate" never
    # finds it. Second reference: ROSE's removal of the same target (runs/r80/rose, trained to remove side effects);
    # pixels near the target that ROSE changed (blurred luma diff > 12) are its shadow, filled from the plate where the
    # plate agrees with ROSE there, else from ROSE.
    rose = None
    # ROSE removals made for the round-93 target of picnic remove_apple (a static blanket item, not the rolling apple):
    # their "clean" frames still show the apple, so neither ROSE reference is valid for that case (round 106 check)
    rose_bad = i in {"picnic_apple_ball__edit_remove_apple"}
    rp = R / "runs/r80/rose" / f"{i}__cond.npz"
    if foot is not None and not rose_bad and rp.exists() and json.load(open(R / "runs/r93/oracle.json")).get(i, {}).get("oracle") == tgt:
        rv = np.load(rp)["v"]
        rose = lambda t: cv2.resize(rv[min(t, len(rv) - 1)], (1280, 720), interpolation=cv2.INTER_CUBIC)
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 2.0)
    # round 105 QA (the dominoes still show ghosts): the median plate does not match each frame's shading and the
    # tracker's masks of falling bodies are partial, so erased areas showed mottled patches and leftover pieces. The
    # fill for every erased area is ROSE's removal of ALL bodies in that frame (runs/r80/rose/<id>__all.npz, a learned
    # per-frame clean background), colour-matched to the frame; erased areas are dilated 25 px. Plate when absent.
    rose_all = None
    rap = R / "runs/r80/rose_body" / f"{i}__all.npz"  # the old rose/ removal erased the air-hockey table
    if not rap.exists():  # (a non-body table track, mallet_3, was in its mask); rose_body = real bodies only (round 98d)
        rap = R / "runs/r80/rose" / f"{i}__all.npz"
    if kind == "DELETE" and rap.exists() and not rose_bad:
        rav = np.load(rap)["v"]
        rose_all = lambda t: cv2.resize(rav[min(t, len(rav) - 1)], (1280, 720), interpolation=cv2.INTER_CUBIC)

    def harmonize(fill, fr, a, allb):
        """round 105 QA (pale patches): the fill's brightness is corrected to the real frame around the region with a
        smooth offset field (normalized convolution of frame - fill on a 12 px ring outside the region and every body)"""
        if not a.any():
            return fill
        ring = (cv2.dilate(a.astype(np.uint8), k(25)) > 0) & ~a & ~allb
        if ring.sum() < 50:
            return fill
        d = (fr.astype(np.float32) - fill.astype(np.float32)) * ring[..., None]
        w = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 30)
        off = cv2.GaussianBlur(d, (0, 0), 30) / np.maximum(w, 1e-4)[..., None]
        off[w < 1e-3] = 0
        return (fill.astype(np.float32) + off).clip(0, 255).astype(np.uint8)

    def blend(fill, fr, a, allb):
        """round 105 QA: the fill pasted seamlessly (Poisson, cv2.seamlessClone) into the frame; body pixels at the
        region's edge are first replaced by the fill so the dark bodies do not bleed into it"""
        a = a.copy()
        a[:3, :] = a[-3:, :] = False
        a[:, :3] = a[:, -3:] = False
        if a.sum() < 20:
            return fill
        dstp = fr.copy()
        dstp[allb] = fill[allb]
        ys, xs = np.nonzero(a)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        m8 = (a * 255).astype(np.uint8)
        try:
            out = cv2.seamlessClone(fill, dstp, m8, ((x0 + x1 + 1) // 2, (y0 + y1 + 1) // 2), cv2.NORMAL_CLONE)
        except cv2.error:
            return harmonize(fill, fr, a, allb)
        return out

    def shadow_of(mask_t, ref_l, src_l, rel=True, rad=41):
        """pixels within 20 px of the mask, where the plate is reliable, darker than the reference by > 16, in
        components touching the mask"""
        near = (cv2.dilate(mask_t, k(rad)) > 0) & (reliable if rel else True)
        dark = (near & (ref_l - src_l > (16 if rel else 10))).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k(3))
        _, lab = cv2.connectedComponents(dark)
        touch = cv2.dilate(mask_t, k(9)) > 0
        sh = np.zeros((720, 1280), bool)
        for c in np.unique(lab[touch & (dark > 0)]):
            if c:
                sh |= lab == c
        return sh
    # movers (predicted path leaves the source path), excluding the deleted object; audit 5: a body predicted to
    # vanish (NaN) while its source track is valid deviates (r60.zone_of rule) -> erased, nothing pasted
    movers, t0 = [], {}
    for n in bodies:
        if n == tgt or n not in pz.files:
            continue
        p, u = pz[n][:T][t_e:], U[n][t_e:]
        gone = np.isnan(p[:, 0]) & ~np.isnan(u[:, 0])
        d = np.where(gone, 1e9, np.linalg.norm(np.nan_to_num(p - u), axis=1))
        if len(d) and d.max() > 8.0:
            movers.append(n)
            t0[n] = t_e + max(int(np.argmax(d > 8.0)) - 2, 0)  # audit 13: edited only from where it leaves its path
    E = src.copy()
    sprite_cache = {}

    def sprite(n, q):
        if (n, q) not in sprite_cache:
            m = cv2.erode(M[n][q], k(3))
            for o in bodies:
                if o != n:  # round 106 (white die pips rode on the red die): a wider margin around the deleted body
                    # round 110s (bowling: pins overlap from this camera, a 7 px band cut at every contact kept ~30 % of
                    # each pin; the tracker masks already partition the pixels): R104_NEIGH=1 subtracts neighbours raw
                    m[cv2.dilate(M[o][q], k(15 if o == tgt else int(os.environ.get("R104_NEIGH", "7")))) > 0] = 0
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                sprite_cache[(n, q)] = None
            else:
                # round 105 (pasted objects "float"): the sprite carries its own cast shadow from frame q
                # as a darkening ratio src / plate, pasted at the same offset under the sprite
                sh = shadow_of(M[n][q], plate_l, src[q].astype(np.float32).mean(-1))
                sm = m > 0
                box_m = sm | sh
                ys, xs = np.nonzero(box_m)
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                ratio = np.clip(src[q][y0:y1, x0:x1].astype(np.float32) / np.maximum(plate[y0:y1, x0:x1].astype(np.float32), 1.0), 0.2, 1.0)
                sprite_cache[(n, q)] = (src[q][y0:y1, x0:x1].copy(), sm[y0:y1, x0:x1], U[n][q] - np.array([x0, y0]),
                                        sh[y0:y1, x0:x1] & ~sm[y0:y1, x0:x1], ratio)
        return sprite_cache[(n, q)]
    rose_px = 0
    last_q = {}
    vis_cache = {}  # round 115
    # round 105: every pixel the harness
    # erases and fills (deleted object + shadow, movers' source footprints + shadows) joins the generator's region,
    # so a fill imperfection is regenerated instead of pinned into the output
    erased = np.zeros((T, 720, 1280), bool)
    agree = np.zeros((T, 720, 1280), bool)  # round 110 (R104_GATE): ROSE and the plate agree here
    GATE = os.environ.get("R104_GATE") == "1"
    PLATE1 = os.environ.get("R104_PLATE1") in ("1", "T")  # round 112: plate first in erased areas; round 113: "T" = target only
    PLATE1M = os.environ.get("R104_PLATE1") == "1"  # round 113: movers' erase keeps ROSE (plate there left domino fragments)
    pasted = np.zeros((T, 720, 1280), bool)
    for t in range(t_e, T):
        fr = E[t]
        src_l = src[t].astype(np.float32).mean(-1)
        act = [n for n in movers if t >= t0[n]]
        allb = np.zeros((720, 1280), bool)
        for o in bodies:
            allb |= cv2.dilate(M[o][t], k(15)) > 0
        clean = None
        if rose_all is not None:
            clean = rose_all(t).astype(np.float32)
            bg = ~(cv2.dilate(allb.astype(np.uint8), k(41)) > 0)
            if bg.sum() > 2000:
                for ch in range(3):
                    a_, b_ = np.polyfit(clean[..., ch][bg][::7], src[t][..., ch][bg][::7].astype(np.float32), 1)
                    clean[..., ch] = a_ * clean[..., ch] + b_
            clean = clean.clip(0, 255).astype(np.uint8)
            if GATE:
                dd = cv2.GaussianBlur(np.abs(clean.astype(np.float32) - plate.astype(np.float32)).max(-1), (0, 0), 2.0)
                agree[t] = (dd < 12) & reliable
        keep = np.zeros((720, 1280), bool)  # unchanged bodies are never painted over
        for n in bodies:
            if n != tgt and n not in act:
                keep |= M[n][t] > 0
        if foot is not None:
            sh = shadow_of(M[tgt][t], plate_l, src_l)
            fill = plate.copy()
            sh &= cv2.dilate(M[tgt][t], k(41)) > 0  # round 105 QA: 81 px caught 35k px of real scene shading
            if rose is not None:
                rt = rose(t).astype(np.float32)
                # round 105 QA: ROSE runs at 832x480 and shifts colour; matched to the source per channel (gain,
                # offset) on a ring around the target outside every body, so its pixels do not show as pale blotches
                ring = (cv2.dilate(M[tgt][t], k(161)) > 0) & ~(cv2.dilate(M[tgt][t], k(81)) > 0)
                for o in bodies:
                    ring &= ~(cv2.dilate(M[o][t], k(15)) > 0)
                if ring.sum() > 500:
                    for ch in range(3):
                        a_, b_ = np.polyfit(rt[..., ch][ring], src[t][..., ch][ring].astype(np.float32), 1)
                        rt[..., ch] = a_ * rt[..., ch] + b_
                rt = rt.clip(0, 255).astype(np.uint8)
                rt_l = blur(rt.astype(np.float32).mean(-1))
                # filled from ROSE, not the plate; ROSE-confirmed shadows are searched within 80 px (an airborne
                # ball's shadow on the wall lies far from the ball: toy_car)
                shr = shadow_of(M[tgt][t], rt_l, blur(src_l), rel=False, rad=161)
                rose_px += int((shr & ~sh).sum())
                sh |= shr
                off = ((np.abs(blur(plate_l) - rt_l) > 12) | ~reliable) & sh  # shadow pixels the plate cannot fill take ROSE
                fill[off] = rt[off]
            shadow_px += int(sh.sum())
            a = ((cv2.dilate(M[tgt][t], k(25)) > 0) | sh) & ~keep
            src_fill = clean if clean is not None else fill
            if clean is not None:  # round 106 (ball_block after_impact): ROSE left a blurred copy of the fast-moving block;
                # inside the target's footprint, where ROSE's frame still looks like the source, ROSE did not remove it
                fp = cv2.dilate(M[tgt][t], k(15)) > 0
                same = blur(np.abs(clean.astype(np.float32) - src[t].astype(np.float32)).max(-1)) < 15
                bad_r = fp & same
                if bad_r.any():
                    src_fill = clean.copy()
                    src_fill[bad_r] = fill[bad_r]
            if PLATE1:  # round 112: the plate saw the real background where reliable; ROSE only where it never did
                src_fill = src_fill.copy()
                src_fill[reliable] = fill[reliable]
            fr[a] = blend(src_fill, fr, a, allb)[a]
            erased[t] |= a | ((cv2.dilate(M[tgt][t], k(61)) > 0) & ~keep)  # round 106: its shadow, wherever it falls, is free
        for n in act:  # erase at the source position, with its own shadow (audit 3)
            a = ((cv2.dilate(M[n][t], k(25)) > 0) | shadow_of(M[n][t], plate_l, src_l)) & ~keep
            mf = clean if clean is not None else plate
            if PLATE1M and clean is not None:
                mf = clean.copy()
                mf[reliable] = plate[reliable]
            fr[a] = blend(mf, fr, a, allb)[a]
            erased[t] |= a | ((cv2.dilate(M[n][t], k(61)) > 0) & ~keep)  # round 106: picnic soccer-ball shadow left behind
        for n in sorted(act, key=lambda n: np.nan_to_num(pz[n][t, 1])):
            p = pz[n][t]
            if np.isnan(p[0]):
                continue
            cand = [q for q in range(T) if M[n][q].sum() > 30 and not np.isnan(U[n][q, 0])]
            if not cand:
                continue
            if os.environ.get("R104_SPRITEFULL") == "1":  # round 115 (11-17 audit): only frames where the body is fully visible
                if n not in vis_cache:
                    oth = [o for o in bodies if o != n]
                    vis = {}
                    for q in cand:
                        occ = np.zeros((720, 1280), bool)
                        for o in oth:
                            occ |= cv2.dilate(M[o][q], k(15)) > 0
                        vis[q] = int((M[n][q].astype(bool) & ~occ).sum())
                    vis_cache[n] = vis
                vis = vis_cache[n]
                ref = np.percentile(list(vis.values()), 90)
                full = [q for q in cand if vis.get(q, 0) >= 0.85 * ref]
                if full:
                    cand = full
            # round 105 (the toy car stutters): the sprite frame follows the path monotonically (never jumps back
            # to an earlier source frame whose pose differs), so the body keeps the pose sequence of the source
            qprev = last_q.get(n, -1)
            fw = [q for q in cand if q >= qprev] or cand
            q = fw[int(np.argmin([np.linalg.norm(U[n][q] - p) + 0.02 * abs(q - max(qprev, 0)) for q in fw]))]
            last_q[n] = q
            sp = sprite(n, q)
            if sp is None:
                continue
            img, m, c, shm, ratio = sp
            x0, y0 = int(round(p[0] - c[0])), int(round(p[1] - c[1]))
            h, w = m.shape
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, 1280), min(y0 + h, 720)
            if xa >= xb or ya >= yb:
                continue
            sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
            ss = shm[sl] & ~keep[ya:yb, xa:xb]
            blk = fr[ya:yb, xa:xb].astype(np.float32)
            blk[ss] = blk[ss] * ratio[sl][ss]
            fr[ya:yb, xa:xb] = blk.round().clip(0, 255).astype(np.uint8)
            mm = m[sl]
            fr[ya:yb, xa:xb][mm] = img[sl][mm]
            pasted[t, ya:yb, xa:xb] |= mm
        E[t] = fr
    # region: the r60.zone_of box over the movers only
    case2 = dict(case)
    case2["inputs"] = {n: v for n, v in case["inputs"].items() if n in movers}
    td, box, _ = r60.zone_of(case2, {n: pz[n] for n in movers}) if movers else (None, None, [])
    z = np.zeros((96, 360, 640), bool)
    if box:
        z[t_e:, box[1]:box[3], box[0]:box[2]] = True
    for t in range(t_e, T):
        if erased[t].any():
            z[t] |= cv2.resize(cv2.dilate(erased[t].astype(np.uint8), k(17)), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
    qa = {"target": tgt, "movers": movers, "t0": t0, "box": box, "rose_ref": rose is not None,
          "rose_all": rose_all is not None, "zone_frac": round(float(z[t_e:].mean()), 4)}
    # round 105 input gate (a ball frozen in mid-air, a die floating): a mover that holds still for 6+
    # frames must hold where the source shows that body at rest or in contact (source speed < 2 px/frame within 10 px);
    # otherwise the input is physically impossible and the case is flagged, never rendered as is
    bad = []
    for n in movers:
        p = pz[n][:T]
        sp = np.linalg.norm(np.diff(U[n], axis=0), axis=1)
        rest = [U[n][j] for j in range(len(sp)) if sp[j] < 2.0 and not np.isnan(U[n][j, 0])]
        t = t0[n]
        while t < T - 6:
            seg = p[t:t + 6]
            if not np.isnan(seg).any() and np.linalg.norm(seg - seg[0], axis=1).max() < 1.0:
                if not rest or min(np.linalg.norm(r - seg[0]) for r in rest) > 10.0:
                    bad.append({"body": n, "from": int(t), "at": [round(float(seg[0][0])), round(float(seg[0][1]))]})
                    break
                t += 6
            else:
                t += 1
    qa["static_off_support"] = bad
    if foot is not None:
        res = []
        for t in range(t_e, T):
            fp = cv2.dilate(M[tgt][t], k(15)) > 0
            if fp.any():
                res.append(np.abs(E[t][fp].astype(np.float32) - plate[fp].astype(np.float32)).mean())
        qa["residue_vs_plate"] = round(float(np.mean(res)), 2) if res else 0.0
        qa["shadow_px_per_frame"] = round(shadow_px / max(1, T - t_e))
        qa["rose_only_shadow_px_per_frame"] = round(rose_px / max(1, T - t_e))
    # round 105 (user 11-15, D95b artifacts were all hand-made pixels copied by H3): every erased/filled pixel away from
    # a pasted object is FREE: H3 draws it from pure noise and the scene around it, nothing of the fill is injected
    free = np.zeros((96, 360, 640), bool)
    for t in range(t_e, T):
        if erased[t].any():
            f = cv2.dilate(erased[t].astype(np.uint8), k(17)) > 0
            f &= ~(cv2.dilate(pasted[t].astype(np.uint8), k(41)) > 0)
            if GATE and agree[t].any():  # round 110: trust the fill where both background estimates agree
                f &= ~(cv2.erode(agree[t].astype(np.uint8), k(9)) > 0)
            for o in bodies:  # unchanged bodies stay injected / pinned
                if o != tgt and o not in movers:
                    f &= ~(cv2.dilate(M[o][t], k(25)) > 0)
            free[t] = cv2.resize(f.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
    free &= z
    qa["free_frac"] = round(float(free[t_e:].mean()), 4)
    # round 108: every body pixel E shows (pasted movers, unchanged bodies), for the token-level rule in r24_h3 (a
    # token is free if ANY frame of its latent group has a free pixel, so a mover pasted next to the area it just left
    # was replaced by pure noise: picnic apple dropped, air-hockey mallet drifted, table_drop extra ball)
    obj = np.zeros((96, 360, 640), bool)
    for t in range(t_e, T):
        b_ = pasted[t].copy()
        for o in bodies:
            if o != tgt and o not in movers:
                b_ |= M[o][t] > 0
        obj[t] = cv2.resize(cv2.dilate(b_.astype(np.uint8), k(5)), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
    obj &= z
    qa["obj_frac"] = round(float(obj[t_e:].mean()), 4)
    return E, (z, free, obj), qa, t_e


def build(kind, which):
    import r30_inputs as R30
    from PIL import Image
    (O / f"zones_{kind}{SUF}").mkdir(parents=True, exist_ok=True)
    (O / f"qa_{kind}{SUF}").mkdir(parents=True, exist_ok=True)  # one file per case: several build jobs run at once
    todo = ids(kind) if which == "all" else which.split(",")
    for i in todo:
        d = O / f"inputs_{kind}{SUF}" / i
        if (d / "meta.json").exists():
            continue
        out = build_one(i, kind)
        if out is None:
            print("skip", i, flush=True)
            continue
        E, (z, free, obj), qa, t_e = out
        (O / f"obj_{kind}{SUF}").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(O / f"obj_{kind}{SUF}" / f"{i}.npz", obj=np.packbits(obj.reshape(-1)))
        np.savez_compressed(O / f"zones_{kind}{SUF}" / f"{i}.npz", zone=np.packbits(z.reshape(-1)))
        (O / f"free_{kind}{SUF}").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(O / f"free_{kind}{SUF}" / f"{i}.npz", free=np.packbits(free.reshape(-1)))
        v = np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BICUBIC)) for f in E])
        if len(v) < 96:
            v = np.concatenate([v, np.repeat(v[-1:], 96 - len(v), 0)])
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", v)
        R30.write(d / "src.mp4", v)
        ef = np.concatenate([E, np.repeat(E[-1:], 96 - len(E), 0)]) if len(E) < 96 else E[:96]
        R30.write(d / "e_full.mp4", ef)  # 1280x720: the final video keeps these pixels outside the region
        dc = R / "runs/r105/delcap/prompts" / f"{i}.txt"  # round 105: delete prompts = captions of E after the edit
        (d / "prompt.txt").write_text(dc.read_text() if kind == "DELETE" and dc.exists() else (R / PROMPT[kind][0] / i / "prompt.txt").read_text())
        json.dump({"pair": i, "t_e": int(t_e), "frames": 96, "arm": f"r104 {kind} single edited video", "kind": kind}, open(d / "meta.json", "w"))
        json.dump(qa, open(O / f"qa_{kind}{SUF}" / f"{i}.json", "w"), indent=1)
        print(i, qa, flush=True)


def fill(kind):
    """the never-uncovered pixels of each plate (Telea smeared them: radial blur on wood, pale wedges on the domino
    table) filled by MiniMax-Remover run on a still clip of the plate with that mask; the mean over its frames."""
    import cv2
    import torch
    from PIL import Image
    repo, wts = R / "third_party/MiniMax-Remover", R / "weights/minimax-remover"
    sys.path.insert(0, str(repo))
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import UniPCMultistepScheduler
    from pipeline_minimax_remover import Minimax_Remover_Pipeline
    from transformer_minimax_remover import Transformer3DModel
    W, H, NF = 832, 480, 33
    pipe = None
    for pf in sorted((O / f"plates_{kind}").glob("*.npz")):
        z = dict(np.load(pf))
        if "filled" in z:
            continue
        never = np.unpackbits(z["never"])[: 720 * 1280].reshape(720, 1280).astype(np.uint8)
        if never.sum() < 50:
            z["filled"] = z["plate"]
            np.savez_compressed(pf, **z)
            continue
        if pipe is None:
            pipe = Minimax_Remover_Pipeline(transformer=Transformer3DModel.from_pretrained(str(wts / "transformer"), torch_dtype=torch.float16),
                                            vae=AutoencoderKLWan.from_pretrained(str(wts / "vae"), torch_dtype=torch.float16),
                                            scheduler=UniPCMultistepScheduler.from_pretrained(str(wts / "scheduler"))).to("cuda")
        m = cv2.dilate(never, np.ones((15, 15), np.uint8))
        im = np.asarray(Image.fromarray(z["plate"]).resize((W, H), Image.BICUBIC))
        mk = np.asarray(Image.fromarray(m * 255).resize((W, H), Image.NEAREST)) > 127
        img = torch.from_numpy(np.repeat(im[None], NF, 0)).float() / 127.5 - 1.0
        msk = torch.from_numpy(np.repeat(mk[None, ..., None], NF, 0).astype(np.float32))
        out = pipe(images=img, masks=msk, num_frames=NF, height=H, width=W, num_inference_steps=12,
                   generator=torch.Generator("cuda").manual_seed(42), iterations=6).frames[0]
        f = (np.asarray(out).mean(0) * 255).round().clip(0, 255).astype(np.uint8)
        f = np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC))
        a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)[..., None]
        z["filled"] = (a * f + (1 - a) * z["plate"]).round().clip(0, 255).astype(np.uint8)
        np.savez_compressed(pf, **z)
        print(pf.stem, "filled", int(never.sum()), flush=True)


def compose(kind, h3dir, seed, arm):
    """final video at full resolution: the edited video E (1280x720, e_full.mp4) everywhere, H3's output (upscaled
    from 360x640) only inside the region from the pinned prefix on, feathered 6 px; written to the PCVE prediction
    root predictions/s2_<arm>/videos/<scene>/<case>.mp4"""
    import av
    import cv2
    import r60
    man = r60.manifest()
    n = 0
    # audit 11: every benchmark case of this kind gets a video; a case with no r104 output is the unedited source
    # (counted), never a silently missing file (the scorer would drop it from the mean) or another arm's output
    import shutil
    allc = sorted(k for k, e in man.items() if e["edit_kind"] == kind)
    fb = 0
    for i in allc:
        e = man[i]
        d = O / f"inputs_{kind}{SUF}" / i
        dst = R / f"runs/r55/eval_root/predictions/s2_{arm}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if dst.is_symlink():
            dst.unlink()
        if not (d / "e_full.mp4").exists():
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(BM / e["source_video"], dst)
            fb += 1
            continue
        g = R / h3dir / f"{i}__f1_s{seed}.npz"
        if dst.exists() or not g.exists() or not (d / "e_full.mp4").exists():
            continue
        z = np.load(g)
        gen, hold = z["gen"][:96], int(z["pinned_frames"])
        with av.open(str(d / "e_full.mp4")) as c:
            E = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])[:96]
        zone = np.unpackbits(np.load(O / f"zones_{kind}{SUF}" / f"{i}.npz")["zone"])[: 96 * 360 * 640].reshape(96, 360, 640)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(dst), "w") as c:
            st = c.add_stream("libx264", rate=24)
            st.width, st.height, st.pix_fmt = 1280, 720, "yuv420p"
            st.options = {"crf": "18"}
            for t in range(len(E)):
                f = E[t]
                if t >= hold and zone[min(t, 95)].any():
                    zt = cv2.resize(zone[min(t, 95)].astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST) > 0
                    up = cv2.resize(gen[min(t, len(gen) - 1)], (1280, 720), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                    # round 105 ( in air hockey): H3's tone inside the region drifts from the
                    # pinned pixels outside it, which a 6 px feather showed as a box. The H3 output is corrected toward
                    # E with a smooth offset field measured on a ring just inside the region's border, then feathered
                    # over 24 px
                    ring = zt & ~(cv2.erode(zt.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0)
                    if ring.sum() > 200:
                        dlt = (E[t].astype(np.float32) - up) * ring[..., None]
                        w = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 40)
                        off = cv2.GaussianBlur(dlt, (0, 0), 40) / np.maximum(w, 1e-4)[..., None]
                        off[w < 1e-3] = 0
                        up = up + off
                    a = cv2.GaussianBlur(zt.astype(np.float32), (0, 0), 8)
                    a = np.minimum(a * 2.0, 1.0) * zt + a * ~zt  # full H3 inside, soft 24 px blend across the border
                    a = a[..., None]
                    f = (a * up + (1 - a) * f.astype(np.float32)).round().clip(0, 255).astype(np.uint8)
                for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                    c.mux(pk)
            for pk in st.encode():
                c.mux(pk)
        n += 1
    print("composed", arm, n, "unedited-source fallback", fb, "of", len(allc), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "compose":
        compose(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif sys.argv[1] == "fill":
        fill(sys.argv[2])
    else:
        build(sys.argv[2], sys.argv[3])
