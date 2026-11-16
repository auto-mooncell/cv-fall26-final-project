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
                                  runs/r104/zones_<KIND>/<id>.npz, runs/r104/qa_<KIND>.json (residue in the footprint)"""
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
PRED = {"DELETE": ("runs/r92/pred", "runs/r93v/pred", "runs/r93s/pred"), "SET": ("runs/r98s/pred",)}
PROMPT = {"DELETE": ("runs/r95b/inputs_D95",), "SET": ("runs/r98s/inputs_QZ",)}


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
    pf = next((R / p / f"{i}.npz" for p in PRED[kind] if (R / p / f"{i}.npz").exists()), None)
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
    U = {n: TR.fill(case["inputs"][n]["uv"])[:T] if n in case["inputs"] else TR.fill(st[n]["uv"])[:T] for n in bodies}
    k = lambda s: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    # background plate
    cover = np.zeros((T, 720, 1280), bool)
    for n in bodies:
        for t in range(T):
            cover[t] |= cv2.dilate(M[n][t], k(41)) > 0
    plate = OS.clean_plate(src, cover)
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
    # movers (predicted path leaves the source path), excluding the deleted object
    movers = []
    for n in bodies:
        if n == tgt or n not in pz.files:
            continue
        d = np.linalg.norm(np.nan_to_num(pz[n][:T][t_e:] - U[n][t_e:]), axis=1)
        if len(d) and d.max() > 8.0:
            movers.append(n)
    E = src.copy()
    sprite_cache = {}

    def sprite(n, q):
        if (n, q) not in sprite_cache:
            m = cv2.erode(M[n][q], k(3))
            for o in bodies:
                if o != n:
                    m[cv2.dilate(M[o][q], k(7)) > 0] = 0
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                sprite_cache[(n, q)] = None
            else:
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                sprite_cache[(n, q)] = (src[q][y0:y1, x0:x1].copy(), m[y0:y1, x0:x1] > 0, U[n][q] - np.array([x0, y0]))
        return sprite_cache[(n, q)]
    for t in range(t_e, T):
        fr = E[t]
        keep = np.zeros((720, 1280), bool)  # unchanged bodies are never painted over
        for n in bodies:
            if n != tgt and n not in movers:
                keep |= M[n][t] > 0
        if foot is not None:
            near = cv2.dilate(M[tgt][t], k(81)) > 0
            dark = (near & (plate_l - src[t].astype(np.float32).mean(-1) > 12)).astype(np.uint8)
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k(3))
            n_, lab = cv2.connectedComponents(dark)
            touch = cv2.dilate(M[tgt][t], k(9)) > 0
            sh = np.zeros((720, 1280), bool)
            for c in np.unique(lab[touch & (dark > 0)]):
                if c:
                    sh |= lab == c
            shadow_px += int(sh.sum())
            a = ((cv2.dilate(M[tgt][t], k(15)) > 0) | sh) & ~keep
            fr[a] = plate[a]
        for n in movers:  # erase at the source position
            a = (cv2.dilate(M[n][t], k(15)) > 0) & ~keep
            fr[a] = plate[a]
        for n in sorted(movers, key=lambda n: np.nan_to_num(pz[n][t, 1])):
            p = pz[n][t]
            if np.isnan(p[0]):
                continue
            cand = [q for q in range(T) if M[n][q].sum() > 30 and not np.isnan(U[n][q, 0])]
            if not cand:
                continue
            q = cand[int(np.argmin([np.linalg.norm(U[n][q] - p) + (0.0 if q <= t else 0.5) for q in cand]))]
            sp = sprite(n, q)
            if sp is None:
                continue
            img, m, c = sp
            x0, y0 = int(round(p[0] - c[0])), int(round(p[1] - c[1]))
            h, w = m.shape
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, 1280), min(y0 + h, 720)
            if xa >= xb or ya >= yb:
                continue
            mm = m[ya - y0:yb - y0, xa - x0:xb - x0]
            fr[ya:yb, xa:xb][mm] = img[ya - y0:yb - y0, xa - x0:xb - x0][mm]
        E[t] = fr
    # region: the r60.zone_of box over the movers only
    case2 = dict(case)
    case2["inputs"] = {n: v for n, v in case["inputs"].items() if n in movers}
    td, box, _ = r60.zone_of(case2, {n: pz[n] for n in movers}) if movers else (None, None, [])
    z = np.zeros((96, 360, 640), bool)
    if box:
        z[t_e:, box[1]:box[3], box[0]:box[2]] = True
    qa = {"target": tgt, "movers": movers, "box": box}
    if foot is not None:
        res = []
        for t in range(t_e, T):
            fp = cv2.dilate(M[tgt][t], k(15)) > 0
            if fp.any():
                res.append(np.abs(E[t][fp].astype(np.float32) - plate[fp].astype(np.float32)).mean())
        qa["residue_vs_plate"] = round(float(np.mean(res)), 2) if res else 0.0
        qa["shadow_px_per_frame"] = round(shadow_px / max(1, T - t_e))
    return E, z, qa, t_e


def build(kind, which):
    import r30_inputs as R30
    from PIL import Image
    (O / f"zones_{kind}").mkdir(parents=True, exist_ok=True)
    (O / f"qa_{kind}").mkdir(parents=True, exist_ok=True)  # one file per case: several build jobs run at once
    todo = ids(kind) if which == "all" else which.split(",")
    for i in todo:
        d = O / f"inputs_{kind}" / i
        if (d / "meta.json").exists():
            continue
        out = build_one(i, kind)
        if out is None:
            print("skip", i, flush=True)
            continue
        E, z, qa, t_e = out
        np.savez_compressed(O / f"zones_{kind}" / f"{i}.npz", zone=np.packbits(z.reshape(-1)))
        v = np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BICUBIC)) for f in E])
        if len(v) < 96:
            v = np.concatenate([v, np.repeat(v[-1:], 96 - len(v), 0)])
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", v)
        R30.write(d / "src.mp4", v)
        ef = np.concatenate([E, np.repeat(E[-1:], 96 - len(E), 0)]) if len(E) < 96 else E[:96]
        R30.write(d / "e_full.mp4", ef)  # 1280x720: the final video keeps these pixels outside the region
        (d / "prompt.txt").write_text((R / PROMPT[kind][0] / i / "prompt.txt").read_text())
        json.dump({"pair": i, "t_e": int(t_e), "frames": 96, "arm": f"r104 {kind} single edited video", "kind": kind}, open(d / "meta.json", "w"))
        json.dump(qa, open(O / f"qa_{kind}" / f"{i}.json", "w"), indent=1)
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
    for d in sorted((O / f"inputs_{kind}").iterdir()):
        i = d.name
        e = man[i]
        dst = R / f"runs/r55/eval_root/predictions/s2_{arm}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        g = R / h3dir / f"{i}__f1_s{seed}.npz"
        if dst.exists() or not g.exists() or not (d / "e_full.mp4").exists():
            continue
        z = np.load(g)
        gen, hold = z["gen"][:96], int(z["pinned_frames"])
        with av.open(str(d / "e_full.mp4")) as c:
            E = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])[:96]
        zone = np.unpackbits(np.load(O / f"zones_{kind}" / f"{i}.npz")["zone"])[: 96 * 360 * 640].reshape(96, 360, 640)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(dst), "w") as c:
            st = c.add_stream("libx264", rate=24)
            st.width, st.height, st.pix_fmt = 1280, 720, "yuv420p"
            st.options = {"crf": "18"}
            for t in range(len(E)):
                f = E[t]
                if t >= hold and zone[min(t, 95)].any():
                    a = cv2.resize(zone[min(t, 95)].astype(np.float32), (1280, 720), interpolation=cv2.INTER_LINEAR)
                    a = cv2.GaussianBlur(cv2.dilate(a, np.ones((9, 9), np.uint8)), (0, 0), 3)[..., None]
                    up = cv2.resize(gen[min(t, len(gen) - 1)], (1280, 720), interpolation=cv2.INTER_CUBIC)
                    f = (a * up + (1 - a) * f).round().clip(0, 255).astype(np.uint8)
                for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                    c.mux(pk)
            for pk in st.encode():
                c.mux(pk)
        n += 1
    print("composed", arm, n, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "compose":
        compose(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif sys.argv[1] == "fill":
        fill(sys.argv[2])
    else:
        build(sys.argv[2], sys.argv[3])
