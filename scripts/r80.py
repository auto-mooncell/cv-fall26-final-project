"""Round 80: shadow-aware remover. Rounds 77/79 removed bodies with MiniMax-Remover on a dilated object mask; the
mask holds the object only, so its shadow / contact darkening stays (picnic soccer ball: the shadow keeps moving
without the ball; ball_box_rebound: a brown smear where the football stood; domino: dark smudges). ROSE
(Kunbyte-AI/ROSE, removes an object together with its shadows / reflections) replaces MiniMax in both places; nothing
else changes (same target identity runs/r77/oracle.json, same predicted paths runs/r60/pred, same paste rule as r79).
  remove  (GPU, ROSE env)  -> runs/r80/rose/<id>__{cond,all}.npz  (97-frame ROSE output at 480x832, uint8)
            cond = target only (condition video), all = every tracked body (proxy background); frames >= t_e masked
  build   (CPU)            -> runs/r80/inputs_QZw/<id> (src = proxy v3, none = ROSE condition) and
                              runs/r80/inputs_Gw/<id> (src = G proxy as before, none = ROSE condition)
  root ARM (CPU)           -> predictions/s2_<ARM> (cases without a round-80 input link the arm it is compared with)
Composite: ROSE pixels replace the source where they differ from it (blurred |diff| > 12, components touching the
body mask dilated by 121 px at 1280x720) plus the body mask dilated by 31 px; feathered sigma 4. Frames < t_e: source."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
BM = R / "data/benchmarks/PCVE-RigidBench-full"
O = R / "runs/r80"
PRED = Path(os.environ.get("R80_PRED", str(R / "runs/r60/pred")))  # round 81: identity-fixed predictions
QZDIR = os.environ.get("R80_QZDIR", "inputs_QZw")
H, W, NF = 480, 832, 97


def cases():
    import oracle_sprites as OS
    import r60
    import tracks as TR
    orc = json.load(open(os.environ.get("R77_ORACLE", str(R / "runs/r77/oracle.json"))))
    out = {}
    only = os.environ.get("R80_ONLY")
    for i, e in r60.manifest().items():
        if e["edit_kind"] != "DELETE" or (only and i not in only.split(",")):
            continue
        tgt = orc.get(i, {}).get("oracle")
        if not tgt:
            continue
        srcs = sorted(OS.CACHE.glob(f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz"),
                      key=lambda f: -len({k.split('__')[0] for k in np.load(f).files}))
        if not srcs:
            continue
        out[i] = (e, tgt, srcs[0])
    return out


def masks(st, T):
    import cv2
    return {n: np.stack([cv2.resize(st[n]["mask"][t].astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST) > 0
                         for t in range(T)]) for n in st}


def remove():
    import torch
    from PIL import Image
    import oracle_sprites as OS
    import r66
    import r67_rose as RO
    import tracks as TR
    (O / "rose").mkdir(parents=True, exist_ok=True)
    todo = []
    for i, (e, tgt, sf) in cases().items():
        for kind in ("cond", "all"):
            if not (O / (os.environ.get("R80_ROSE_ALL", "rose") if kind == "all" else "rose") / f"{i}__{kind}.npz").exists():
                todo.append((i, kind))
    print("todo", len(todo), flush=True)
    if not todo:
        return
    pipe = RO.build()
    from rose.utils.utils import get_video_and_mask
    cs = cases()
    for i, kind in todo:
        dst = O / (os.environ.get("R80_ROSE_ALL", "rose") if kind == "all" else "rose") / f"{i}__{kind}.npz"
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
        t0 = time.time()
        e, tgt, sf = cs[i]
        st = TR.dedupe(OS.tracks(sf))
        src, fps = r66.read(BM / e["source_video"])
        T = min(len(src), 96)
        src = src[:T]
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        body = [n for n in st if n == tgt or (st[n]["area"] > 0).any() or not os.environ.get("R80_BODYONLY")]
        M = masks({n: st[n] for n in ([tgt] if kind == "cond" else body)}, T)  # round 98: no table-sized non-body tracks
        m = np.zeros((T, 720, 1280), bool)
        for x in M.values():
            m |= x
        m[:t_e] = False
        idx = [min(t, T - 1) for t in range(NF)]
        fr = [np.asarray(Image.fromarray(src[k]).resize((W, H), Image.BICUBIC)) for k in idx]
        mk = [np.asarray(Image.fromarray(m[k].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) for k in idx]
        vid_t, mask_t, _, _ = get_video_and_mask(input_video_path=fr, video_length=NF, sample_size=[H, W], input_mask_path=mk)
        with torch.no_grad():
            res = pipe(prompt="", video=vid_t, mask_video=mask_t, num_frames=NF, num_inference_steps=50,
                       generator=torch.Generator("cuda").manual_seed(42)).videos
        vid = RO.to_thwc(res)
        np.savez_compressed(dst, v=vid[:T], t_e=t_e)
        claim.unlink(missing_ok=True)
        print(i, kind, vid.shape, f"{time.time() - t0:.0f} s", flush=True)


def region(src, rose, m, t_e):
    """per frame: where ROSE changed the source near the removed bodies (1280x720 float alpha)."""
    import cv2
    T = len(src)
    a = np.zeros((T, 720, 1280), np.float32)
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k61 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for t in range(t_e, T):
        mm = cv2.resize(m[t].astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST)
        if not mm.any():
            continue
        s = cv2.resize(src[t], (640, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
        r = cv2.resize(rose[t], (640, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
        d = cv2.GaussianBlur(np.abs(s - r).mean(-1), (0, 0), 1.5) > 12
        d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, k3)
        near = cv2.dilate(mm, k61) > 0
        n, lab = cv2.connectedComponents(d)
        keep = np.zeros_like(d, bool)
        for c in np.unique(lab[near & (d > 0)]):
            if c:
                keep |= lab == c
        keep |= cv2.dilate(mm, k15) > 0
        a[t] = cv2.GaussianBlur(cv2.resize(keep.astype(np.float32), (1280, 720), interpolation=cv2.INTER_LINEAR), (0, 0), 4)
    return np.clip(a, 0, 1)


def build():
    import cv2
    import oracle_sprites as OS
    import r66
    import tracks as TR
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    rep = {}
    for i, (e, tgt, sf) in cases().items():
        fc, fa = O / "rose" / f"{i}__cond.npz", O / os.environ.get("R80_ROSE_ALL", "rose") / f"{i}__all.npz"
        oq, og = O / QZDIR / i, O / "inputs_Gw" / i
        if not fc.exists() or (oq / "src.mp4").exists():
            continue
        st = TR.dedupe(OS.tracks(sf))
        src, fps = r66.read(BM / e["source_video"])
        T = min(len(src), 96)
        src = src[:T]
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        M = masks(st, T)
        U = {n: TR.fill(st[n]["uv"])[:T] for n in st}
        # condition: target removed by ROSE
        rc = r66.rs(np.load(fc)["v"][:T], 1280, 720)
        ac = region(src, rc, M[tgt], t_e)[..., None]
        cond = (ac * rc + (1 - ac) * src).round().clip(0, 255).astype(np.uint8)
        (O / "R0w").mkdir(parents=True, exist_ok=True)
        r66.write(O / "R0w" / f"{i}.mp4", cond, fps, "12")
        rep[i] = {"target": tgt, "cond_area": float(ac.mean())}
        for od, srcdir in ((oq, None),) + (((og, R / "runs/r55d/inputs_G" / i),) if QZDIR == "inputs_QZw" else ()):
            if srcdir is not None and not (srcdir / "src.mp4").exists():
                continue
            od.mkdir(parents=True, exist_ok=True)
            r66.write(od / "none.mp4", r66.rs(cond, 960, 544), 24.0, "10")
            base = srcdir if srcdir is not None else R / "runs/r60/inputs_QZ" / i
            for g in ("prompt.txt", "meta.json") + (("src.mp4",) if srcdir is not None else ()):
                if not (od / g).exists():
                    os.symlink(os.path.realpath(base / g), od / g)
        # proxy v3 (QZ arm): r79's paste rule over a ROSE background with every body removed
        pf = PRED / f"{i}.npz"
        if not fa.exists() or not pf.exists():
            rep[i]["proxy"] = "missing"
            continue
        pz = np.load(pf)
        pred = {k: pz[k][:T] for k in pz.files}
        ra = r66.rs(np.load(fa)["v"][:T], 1280, 720)
        allm = np.zeros((T, 720, 1280), bool)
        for n in st:
            if os.environ.get("R80_BODYONLY") and n != tgt and not (st[n]["area"] > 0).any():
                continue  # round 98: the air-hockey "mallet_3" track is the table; removing it erased the table
            allm |= M[n]
        aa = region(src, ra, allm, t_e)[..., None]
        prox = src.copy()
        for t in range(t_e, T):
            fr = (aa[t] * ra[t] + (1 - aa[t]) * src[t]).astype(np.float32)
            order = sorted(st, key=lambda n: (U[n][t, 1] if not np.isnan(U[n][t, 1]) else -1))
            for n in order:
                if n == tgt or n not in pred:
                    continue
                p = pred[n][t]
                if np.isnan(p[0]):
                    continue
                d = float(np.linalg.norm(p - U[n][t])) if not np.isnan(U[n][t, 0]) else 1e9
                if d < 4.0:
                    u, off = t, np.zeros(2)
                else:
                    cand = [q for q in range(T) if M[n][q].sum() > 30 and not np.isnan(U[n][q, 0])]
                    if not cand:
                        continue
                    dd = np.array([np.linalg.norm(U[n][q] - p) + (0.0 if q <= t else 0.5) for q in cand])
                    u = cand[int(dd.argmin())]
                    off = p - U[n][u]
                Mtr = np.float32([[1, 0, off[0]], [0, 1, off[1]]])
                dm = cv2.warpAffine(cv2.erode(M[n][u].astype(np.uint8), k3), Mtr, (1280, 720), flags=cv2.INTER_NEAREST)
                im = cv2.warpAffine(src[u], Mtr, (1280, 720), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                al = cv2.GaussianBlur(dm.astype(np.float32), (0, 0), 1.2)[..., None]
                fr = al * im + (1 - al) * fr
            prox[t] = fr.round().clip(0, 255).astype(np.uint8)
        r66.write(oq / "src.mp4", r66.rs(prox, 960, 544), 24.0, "10")
        r66.write(oq / "proxy_720.mp4", prox, 24.0, "14")
        rep[i]["proxy_area"] = float(aa.mean())
        print(i, rep[i], flush=True)
    old = json.load(open(O / "build.json")) if (O / "build.json").exists() else {}
    old.update(rep)
    json.dump(old, open(O / "build.json", "w"), indent=1)


def root(arm, base):
    import av
    from PIL import Image
    import r60
    for i, e in r60.manifest().items():
        if e["edit_kind"] != "DELETE":
            continue
        p = O / f"h3_{arm}" / f"{i}__f1_s42.npz"
        dst = R / f"runs/r55/eval_root/predictions/s2_{arm}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            old = R / f"runs/r55/eval_root/predictions/s2_{base}/videos" / e["scene"] / f"{e['case_id']}.mp4"
            if old.exists():
                os.symlink(os.path.realpath(old), dst)
            continue
        g = np.load(p)["gen"]
        with av.open(str(dst), "w") as c:
            s = c.add_stream("libx264", rate=24)
            s.width, s.height, s.pix_fmt = 1280, 720, "yuv420p"
            s.options = {"crf": "18"}
            for f in g[:96]:
                for pk in s.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                    c.mux(pk)
            for pk in s.encode():
                c.mux(pk)
    print("root", arm, "done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "root":
        root(sys.argv[2], sys.argv[3])
    else:
        {"remove": remove, "build": build}[sys.argv[1]]()
