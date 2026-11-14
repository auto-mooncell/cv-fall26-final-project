"""Round 66: rendering quality against VideoPhysEdit (VPE) with the motion held equal.
VPE's own project-page demos (data/vpe_demo, 5 scenes). For each variant: source video S, VPE's edited output V.
Arms (all on the same motion = V's):
  V    VPE's output as published (768x432 on the synthetic scenes, 1280x720 on real-balls).
  C    composite, no generation: S outside the zone, V inside it (feathered). The free part of our harness (pinning).
  S85  ours: round-55d mechanism. Rows before the end of the edit frame's latent group pinned to C; after it, tokens
       outside the zone pinned to C (= S), tokens inside start from V's latents noised to sigma 0.85 and are denoised
       by the 50-step H3 (seed 42). So H3 follows V's motion and re-renders the zone's pixels.
  S95  as S85 at sigma 0.95 (dose of the same variable).
Zone = (blurred |V - S| > 28 at 640x360, opened, from the edit frame on, unioned over +-3 frames) + the edited
object's demo polygon (nearest keyframe <= t), dilated 12 px at 360p.
Subcommands (cosmos25 + cv_headless_pydeps unless noted):
  prep        -> runs/r66/inputs/<id>/{none.mp4 = C at 1280x720 (H3 cond), src.mp4 = V at 1280x720 (inject),
                 meta.json, prompt.txt}, runs/r66/zones/<id>.npz (packed bool T x 720 x 1280), runs/r66/prep.json
  zonesheet   -> runs/r66/inspect/zone_<id>.jpg (pilots only; V + zone overlay)
  evalgrid    -> runs/r66/eval/<id>/<arm>.mp4 at the eval grid (V's native size), zone_e.npz
  metrics     -> runs/r66/metrics.json
  sheets      -> runs/r66/blind/<n>_{crop,full}.jpg + key.json (arms shuffled per clip, rng 6666)
  unblind     -> runs/r66/labels66_unblind.json from runs/r66/labels66.txt + key.json
"""
import json
import sys
from pathlib import Path

import av
import numpy as np

R = Path("/path/to/project")
D = R / "data/vpe_demo/assets/videos/interactive"
O = R / "runs/r66"
W, Hh = 1280, 720

SRC = {"domino": "domino/source.mp4", "football": "football/hd-leather039-20260930/source-1080p.mp4",
       "ramp": "ramp/source.mp4", "pool": "pool/source-first-window.mp4", "real-balls": "real-balls/crop-16x9/source.mp4"}
FB = "football/hd-leather039-20260930/"
# id, scene, edit type, VPE file, edit frame index (demo frame N -> N-1), edited object id (polygon) or None
MAIN = [
    ("dom_rm1_f1", "domino", "remove", "domino/delete18-20260927/remove-first-frame-1.mp4", 0, "domino-1"),
    ("dom_rm3_f37", "domino", "remove", "domino/delete18-20260927/remove-third-frame-37.mp4", 36, "domino-3"),
    ("dom_mass1_f1", "domino", "mass", "domino/mass18-20260927/first-mass-10x-frame-1.mp4", 0, "domino-1"),
    ("dom_mass2_f31", "domino", "mass", "domino/mass-from0-20260928/second-mass-10x-frame-31.mp4", 30, "domino-2"),
    ("fb_vel_f7", "football", "velocity", FB + "velocity-frame-7.mp4", 6, "football"),
    ("fb_rest_f7", "football", "restitution", FB + "restitution-x2-frame-7.mp4", 6, "football"),
    ("fb_brest_f1", "football", "restitution", FB + "block-restitution-x2-frame-1.mp4", 0, "block"),
    ("fb_rmball_f7", "football", "remove", FB + "remove-ball-frame-7.mp4", 6, "football"),
    ("fb_rmblock_f1", "football", "remove", FB + "remove-block-frame-1.mp4", 0, "block"),
    ("fb_grav_f1", "football", "gravity", FB + "gravity_x05.mp4", 0, None),
    ("ramp_rmred_f1", "ramp", "remove", "ramp/remove_red_f1.mp4", 0, "red"),
    ("ramp_rmblue_f23", "ramp", "remove", "ramp/remove_blue_f23_sparse6.mp4", 22, "blue"),
    ("ramp_massblue_f1", "ramp", "mass", "ramp/mass_blue_f1.mp4", 0, "blue"),
    ("ramp_ins_mid", "ramp", "insert", "ramp/insert_green_middle.mp4", 0, None),
    ("pool_rmtarget", "pool", "remove", "pool/remove-target-first-window.mp4", 0, "target"),
    ("pool_masscue", "pool", "mass", "pool/mass-cue-3x-first-window.mp4", 0, "cue"),
    ("pool_ins_near", "pool", "insert", "pool/insert-yellow-near.mp4", 0, None),
    ("pool_ins_far", "pool", "insert", "pool/insert-yellow-far.mp4", 0, None),
    ("rb_rmblue", "real-balls", "remove", "real-balls/crop-16x9/remove-blue.mp4", 0, "blue"),
    ("rb_rmyellow", "real-balls", "remove", "real-balls/crop-16x9/remove-yellow.mp4", 0, "yellow"),
    ("rb_velyellow", "real-balls", "velocity", "real-balls/crop-16x9/velocity-yellow-half.mp4", 0, "yellow"),
    ("rb_massblue", "real-balls", "mass", "real-balls/crop-16x9/mass-blue-3x.mp4", 0, "blue"),
]
PILOT = [
    ("pilot_dom_rm2_f19", "domino", "remove", "domino/delete18-20260927/remove-second-frame-19.mp4", 18, "domino-2"),
    ("pilot_rb_massyellow", "real-balls", "mass", "real-balls/crop-16x9/mass-yellow-3x.mp4", 0, "yellow"),
]
ITEMS = {x[0]: x for x in MAIN + PILOT}
TAIL_SCENE = {
    "domino": "A fixed camera films {n} large brown brick-textured dominoes on a wooden floor in front of a white wall.",
    "football": "A fixed camera films an empty room with a light grey floor, a window and wooden slats on the wall. {objs}",
    "ramp": "A fixed camera films a wooden table in a living room with a brown sofa behind it. A thick book rests on a small block and forms a ramp on the table. {objs}",
    "pool": "A fixed camera films a pool table with green cloth in a room with a wooden floor and blue curtains. {objs}",
    "real-balls": "A fixed camera films a light wooden table in front of a dark green wall. Two black cylinders lie on their sides at the ends of the table. {objs}",
}
OBJS = {"football": {"football": "a cream-coloured leather ball", "block": "a brown brick block"},
        "ramp": {"red": "a red ball", "blue": "a blue ball", "yellow": "a yellow ball"},
        "pool": {"cue": "a white cue ball", "target": "a black ball"},
        "real-balls": {"blue": "a blue tennis ball", "yellow": "a yellow tennis ball"}}
INSERT = {"ramp": "a green ball", "pool": "a small yellow ball"}


def caption(it):
    i, sc, kind, _, _, obj = it
    if sc == "domino":
        return TAIL_SCENE[sc].format(n="two" if kind == "remove" else "three")
    names = [v for k, v in OBJS[sc].items() if not (kind == "remove" and k == obj)]
    if kind == "insert":
        names.append(INSERT[sc])
    s = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
    return TAIL_SCENE[sc].format(objs=(s[0].upper() + s[1:]) + (" are" if len(names) > 1 else " is") + " in the scene.")


def read(p):
    with av.open(str(p)) as c:
        st = c.streams.video[0]
        fps = float(st.average_rate)
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)]), fps


def write(p, v, fps, crf="10"):
    p.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(p), "w") as c:
        st = c.add_stream("libx264", rate=int(round(fps)))
        st.width, st.height, st.pix_fmt = v.shape[2], v.shape[1], "yuv420p"
        st.options = {"crf": crf}
        for f in v:
            for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


def rs(v, w, h):
    import cv2
    inter = cv2.INTER_AREA if v.shape[2] > w else cv2.INTER_CUBIC
    return np.stack([cv2.resize(f, (w, h), interpolation=inter) for f in v])


def demo():
    return {s["id"]: s for s in json.load(open(R / "data/vpe_demo/interactive-demo.json"))["scenes"]}


def polygons(sc, obj, T, w, h):
    """per-frame polygon (pixels at w x h) of obj from the nearest demo keyframe <= t (frames are 1-based)"""
    if obj is None:
        return [None] * T
    o = next(o for o in demo()[sc]["objects"] if o["id"] == obj)
    tr = sorted(o.get("track", []), key=lambda k: k["frame"])
    out = []
    for t in range(T):
        ks = [k for k in tr if k["frame"] - 1 <= t] or tr[:1]
        out.append(None if not ks else np.array([[x * w, y * h] for x, y in ks[-1]["polygon"]], np.int32))
    return out


def zone_of(S, V, t_e, poly):
    """S, V: T x 360 x 640 x 3. Returns T x 360 x 640 bool."""
    import cv2
    T = len(S)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = np.zeros((T, 360, 640), bool)
    for t in range(t_e, T):
        a = cv2.GaussianBlur(S[t].astype(np.float32), (0, 0), 1.5)
        b = cv2.GaussianBlur(V[t].astype(np.float32), (0, 0), 1.5)
        d = (np.abs(a - b).max(-1) > 20).astype(np.uint8)
        m[t] = cv2.morphologyEx(d, cv2.MORPH_OPEN, k) > 0
    # amendment after the pilots (2026-11-13): the per-frame zone missed the source's soft shadows and objects whose
    # colour is close to the background (brick dominoes on the wood floor), so the source's moving objects survived
    # as faint remnants in C and S. Now one static zone for all frames >= t_e (as round 55c's box): everything that
    # moves in S or in V after t_e (blurred frame-to-frame change > 12), every V-vs-S difference (> 20), and the
    # edited object's polygons, dilated 12 px at 360p.
    # amendment 2 (pilot v2): slow changes (soft shadows of the source's falling objects) stayed outside, left a
    # zone-shaped shadow patch in C and a traced zone outline in S. Add cumulative change against the edit frame
    # (> 8 after a sigma-3 blur) in S and V, and V-vs-S > 10 after the same blur.
    st = m.any(0)
    for X in (S, V):
        prev = cv2.GaussianBlur(X[t_e].astype(np.float32), (0, 0), 1.5)
        ref = cv2.GaussianBlur(X[t_e].astype(np.float32), (0, 0), 3)
        for t in range(t_e + 1, T):
            cur = cv2.GaussianBlur(X[t].astype(np.float32), (0, 0), 1.5)
            d = (np.abs(cur - prev).max(-1) > 12).astype(np.uint8)
            st |= cv2.morphologyEx(d, cv2.MORPH_OPEN, k) > 0
            c3 = cv2.GaussianBlur(X[t].astype(np.float32), (0, 0), 3)
            st |= cv2.morphologyEx((np.abs(c3 - ref).max(-1) > 8).astype(np.uint8), cv2.MORPH_OPEN, k) > 0
            prev = cur
    for t in range(t_e, T):
        a3 = cv2.GaussianBlur(S[t].astype(np.float32), (0, 0), 3)
        b3 = cv2.GaussianBlur(V[t].astype(np.float32), (0, 0), 3)
        st |= cv2.morphologyEx((np.abs(a3 - b3).max(-1) > 10).astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    for t in range(t_e, T):
        if poly[t] is not None:
            pm = np.zeros((360, 640), np.uint8)
            cv2.fillPoly(pm, [poly[t]], 1)
            st |= pm > 0
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    st = cv2.dilate(st.astype(np.uint8), kd) > 0
    u = np.zeros_like(m)
    u[t_e:] = st
    return u


def comp(S, V, z, sig):
    import cv2
    out = S.copy()
    for t in range(len(S)):
        if not z[t].any():
            continue
        a = cv2.GaussianBlur(z[t].astype(np.float32), (0, 0), sig)[..., None]
        a = np.maximum(a, z[t][..., None] * 0.999) if sig == 0 else a
        out[t] = (a * V[t] + (1 - a) * S[t]).round().clip(0, 255).astype(np.uint8)
    return out


def load_pair(it, matched=False):
    """matched (amendment 3): V tone-matched to S. After the edit frame VPE darkens the whole background (pilot
    domino -8 levels, real-balls -4 to -5; r66_diag.py), so any composite with the source shows a zone-shaped seam.
    Per frame and channel, V ~ a S + b is fitted at 640x360 on background pixels (blurred |S - V| < 40) and inverted."""
    import cv2
    i, sc, kind, vp, t_e, obj = it
    S, fs = read(D / SRC[sc])
    V, fv = read(D / vp)
    assert len(S) == len(V), (i, len(S), len(V))
    assert abs(fs - fv) < 0.01, (i, fs, fv)
    if not matched:
        return S, V, fs
    S3, V3 = rs(S, 640, 360).astype(np.float32), rs(V, 640, 360).astype(np.float32)
    Vm = np.empty_like(V)
    for t in range(len(V)):
        bg = np.abs(cv2.GaussianBlur(S3[t], (0, 0), 3) - cv2.GaussianBlur(V3[t], (0, 0), 3)).max(-1) < 40
        x = V[t].astype(np.float32)
        for c in range(3):
            a, b = np.polyfit(S3[t][bg][:, c], V3[t][bg][:, c], 1)
            a = float(np.clip(a, 0.7, 1.4))
            x[..., c] = (x[..., c] - b) / a
        Vm[t] = x.round().clip(0, 255).astype(np.uint8)
    return S, Vm, fs


def prep(only=None):
    import cv2
    rep = {}
    for i, it in ITEMS.items():
        if only and i not in only:
            continue
        _, sc, kind, vp, t_e, obj = it
        o = O / "inputs" / i
        S, V, fps = load_pair(it)
        Vm = load_pair(it, True)[1]
        T = len(S)
        S3, V3 = rs(S, 640, 360), rs(Vm, 640, 360)
        z = zone_of(S3, V3, t_e, polygons(sc, obj, T, 640, 360))
        z7 = np.stack([cv2.resize(f.astype(np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST) > 0 for f in z])
        S7, V7 = rs(S, W, Hh), rs(Vm, W, Hh)
        Vr3 = rs(V, 640, 360).astype(np.float32)
        tone = [float((Vr3[t] - S3[t]).mean(-1)[~z[t]].mean()) for t in range(t_e, T) if (~z[t]).any()]
        C7 = comp(S7, V7, z7, 4.0)
        write(o / "none.mp4", C7, fps)
        write(o / "src.mp4", V7, fps)
        (O / "zones").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(z7), shape=np.array(z7.shape))
        (o / "prompt.txt").write_text(caption(it) + "\n")
        # checks: prefix agreement of V with S (frames < t_e) and the zone's share of the frame
        Se = rs(S, V.shape[2], V.shape[1])
        pre = [float(10 * np.log10(255 ** 2 / max(1e-6, np.mean((Se[t].astype(np.float32) - V[t]) ** 2)))) for t in range(t_e)]
        post = [float(10 * np.log10(255 ** 2 / max(1e-6, np.mean((Se[t].astype(np.float32) - V[t]) ** 2)))) for t in range(t_e, T)]
        meta = {"id": i, "scene": sc, "kind": kind, "vpe": vp, "t_e": t_e, "obj": obj, "T": T, "fps": fps,
                "src_hw": list(S.shape[1:3]), "vpe_hw": list(V.shape[1:3]), "caption": caption(it),
                "zone_frac_mean": round(float(z[t_e:].mean()), 4), "zone_frac_max": round(float(z[t_e:].mean((1, 2)).max()), 4),
                "psnr_V_vs_S_prefix": round(float(np.mean(pre)), 2) if pre else None,
                "psnr_V_vs_S_after": round(float(np.mean(post)), 2),
                "V_minus_S_outside_zone_mean_level": round(float(np.mean(tone)), 2) if tone else None}
        json.dump(meta, open(o / "meta.json", "w"), indent=1)
        rep[i] = meta
        print(json.dumps(meta), flush=True)
    p = O / "prep.json"
    old = json.load(open(p)) if p.exists() else {}
    old.update(rep)
    json.dump(old, open(p, "w"), indent=1)


def zonesheet(ids):
    from PIL import Image, ImageDraw
    for i in ids:
        m = json.load(open(O / "inputs" / i / "meta.json"))
        V, _ = read(O / "inputs" / i / "src.mp4")
        C, _ = read(O / "inputs" / i / "none.mp4")
        z = zone_load(i)
        ts = np.linspace(m["t_e"], m["T"] - 1, 5).round().astype(int)
        rows = []
        for t in ts:
            a = V[t].copy()
            a[z[t]] = (0.6 * a[z[t]] + 0.4 * np.array([255, 0, 255])).astype(np.uint8)
            rows.append(np.concatenate([np.asarray(Image.fromarray(x).resize((480, 270))) for x in (a, C[t])], 1))
        im = Image.fromarray(np.concatenate(rows, 0))
        ImageDraw.Draw(im).text((4, 4), f"{i} t_e {m['t_e']} frames {list(ts)}  left V+zone, right C", fill=(255, 255, 0))
        (O / "inspect").mkdir(parents=True, exist_ok=True)
        im.save(O / "inspect" / f"zone_{i}.jpg", quality=88)
        print("zonesheet", i, flush=True)


def zone_load(i):
    f = np.load(O / "zones" / f"{i}.npz")
    return np.unpackbits(f["zone"])[: int(np.prod(f["shape"]))].reshape(f["shape"]).astype(bool)


ARMS = ("V", "C", "S85", "S95")


def evalgrid(ids):
    """every arm at the eval grid = V's native size; C rebuilt there from V native (no up/down round trip)"""
    import cv2
    for i in ids:
        e = O / "eval" / i
        if (e / "S95.mp4").exists():
            continue
        m = json.load(open(O / "inputs" / i / "meta.json"))
        S, V, fps = load_pair(ITEMS[i])
        h, w = V.shape[1:3]
        Se = rs(S, w, h)
        z = zone_load(i)
        ze = np.stack([cv2.resize(f.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for f in z])
        e.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(e / "zone_e.npz", zone=np.packbits(ze), shape=np.array(ze.shape))
        write(e / "S.mp4", Se, fps, "10")
        write(e / "V.mp4", V, fps, "10")
        write(e / "C.mp4", comp(Se, load_pair(ITEMS[i], True)[1], ze, 4.0 * w / W), fps, "10")
        for a in ("S85", "S95"):
            g, _ = read(O / f"h3_{a}" / f"{i}.mp4")
            write(e / f"{a}.mp4", rs(g[:m['T']], w, h), fps, "10")
        print("evalgrid", i, flush=True)


def eval_load(i):
    e = O / "eval" / i
    v = {a: read(e / f"{a}.mp4")[0] for a in ("S",) + ARMS}
    f = np.load(e / "zone_e.npz")
    z = np.unpackbits(f["zone"])[: int(np.prod(f["shape"]))].reshape(f["shape"]).astype(bool)
    return v, z


def metrics(ids):
    import cv2
    import torch
    lp = None
    try:
        import lpips
        lp = lpips.LPIPS(net="alex", verbose=False).eval()
    except Exception as x:  # noqa: BLE001
        print("no lpips", x, flush=True)
    res = {}
    for i in ids:
        m = json.load(open(O / "inputs" / i / "meta.json"))
        v, z = eval_load(i)
        S, t_e, T = v["S"].astype(np.float32), m["t_e"], len(v["S"])
        h, w = S.shape[1:3]
        sg = 1.5 * w / 640
        ts = range(t_e, T)
        bS = [cv2.GaussianBlur(S[t], (0, 0), sg) for t in range(T)]
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        def cmask(X, t):
            d = np.abs(cv2.GaussianBlur(X[t].astype(np.float32), (0, 0), sg) - bS[t]).max(-1) > 28
            return (cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0) & z[t]

        def lapvar(X, t):
            g = cv2.cvtColor(X[t].astype(np.uint8), cv2.COLOR_RGB2GRAY)
            return float(cv2.Laplacian(g, cv2.CV_32F, ksize=3)[z[t]].var())

        mv = {t: cmask(v["V"], t) for t in ts}
        r = {}
        for a in ("S",) + ARMS:
            X = v[a].astype(np.float32)
            out = ~z[t_e:]
            mse = float(((X[t_e:] - S[t_e:]) ** 2).mean(-1)[out].mean()) if a != "S" else 0.0
            st = {"psnr_out": round(10 * np.log10(255 ** 2 / max(mse, 1e-6)), 2) if a != "S" else None}
            fr = [t for t in ts if z[t].sum() > 50]
            st["sharp_zone"] = round(float(np.mean([lapvar(X, t) for t in fr])), 1)
            fl = [float(np.abs(X[t + 1] - 2 * X[t] + X[t - 1]).mean(-1)[z[t]].mean()) for t in range(max(t_e, 1), T - 1) if z[t].sum() > 50]
            st["flicker_zone"] = round(float(np.mean(fl)), 3)
            if a not in ("S",):
                ious, cds = [], []
                for t in ts:
                    if mv[t].sum() < 50:
                        continue
                    mx = cmask(v[a], t)
                    ious.append((mx & mv[t]).sum() / max(1, (mx | mv[t]).sum()))
                    if mx.sum() >= 20:
                        ya, xa = np.nonzero(mx)
                        yb, xb = np.nonzero(mv[t])
                        cds.append(100 * np.hypot(ya.mean() - yb.mean(), xa.mean() - xb.mean()) / w)
                    else:
                        cds.append(100.0)
                st["motion_iou_med"] = round(float(np.median(ious)), 3) if ious else None
                st["motion_cdist_pct_med"] = round(float(np.median(cds)), 2) if cds else None
            if lp is not None and a != "S":
                with torch.no_grad():
                    sel = list(range(t_e, T, 4))
                    Xf = X[sel].copy()
                    Xf[z[sel]] = S[sel][z[sel]]
                    tx = lambda u: torch.from_numpy(u).permute(0, 3, 1, 2) / 127.5 - 1  # noqa: E731
                    st["lpips_out"] = round(float(lp(tx(Xf), tx(S[sel])).mean()), 4)
            r[a] = st
        res[i] = r
        print(i, json.dumps(r), flush=True)
    json.dump(res, open(O / "metrics.json", "w"), indent=1)


def sheets(ids):
    import hashlib
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(6666)
    order = list(rng.permutation(len(ids)))
    key = {}
    (O / "blind").mkdir(parents=True, exist_ok=True)
    for n, j in enumerate(order, 1):
        i = ids[j]
        m = json.load(open(O / "inputs" / i / "meta.json"))
        v, z = eval_load(i)
        T, t_e = len(v["S"]), m["t_e"]
        h, w = v["S"].shape[1:3]
        perm = rng.permutation(len(ARMS))
        lab = {"ABCD"[k]: ARMS[p] for k, p in enumerate(perm)}
        key[f"{n:02d}"] = {"id": i, **lab}
        ys, xs = np.nonzero(z[t_e:].any(0))
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        cw, chh = (x1 - x0) * 1.3, (y1 - y0) * 1.3
        cw = max(cw, chh * 16 / 9, 0.3 * w)
        chh = cw * 9 / 16
        cw, chh = min(cw, w), min(chh, h)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        X0 = int(np.clip(cx - cw / 2, 0, w - cw))
        Y0 = int(np.clip(cy - chh / 2, 0, h - chh))
        box = (X0, Y0, X0 + int(cw), Y0 + int(chh))
        for kind, tsel, tw in (("crop", np.linspace(t_e, T - 1, 6).round().astype(int), 256),
                               ("full", np.linspace(t_e, T - 1, 4).round().astype(int)[1:], 512)):
            th = tw * 9 // 16
            im = Image.new("RGB", (24 + tw * len(tsel), 18 + 4 * (th + 4)), "black")
            d = ImageDraw.Draw(im)
            d.text((4, 3), f"sheet {n:02d} {kind}  frames {[int(t) for t in tsel]}  (T {T}, edit frame {t_e})", fill="white")
            for r_, L in enumerate("ABCD"):
                y = 18 + r_ * (th + 4)
                d.text((6, y + th // 2 - 6), L, fill="yellow")
                for c_, t in enumerate(tsel):
                    f = Image.fromarray(v[lab[L]][t])
                    f = f.crop(box) if kind == "crop" else f
                    im.paste(f.resize((tw, th), Image.LANCZOS), (24 + c_ * tw, y))
            im.save(O / "blind" / f"{n:02d}_{kind}.jpg", quality=92)
        print("sheet", n, flush=True)
    kp = O / "blind" / "key.json"
    json.dump(key, open(kp, "w"), indent=1)
    hs = hashlib.sha256(kp.read_bytes()).hexdigest()
    (O / "blind" / "key.sha256").write_text(hs + "  key.json\n")
    print("key sha256", hs)


def pilotstrip(ids):
    """unblinded, labelled strips (pipeline check; pilots only): rows S / V / C / S85 / S95, zone crop at 6 times"""
    from PIL import Image, ImageDraw
    for i in ids:
        m = json.load(open(O / "inputs" / i / "meta.json"))
        v, z = eval_load(i)
        T, t_e = len(v["S"]), m["t_e"]
        h, w = v["S"].shape[1:3]
        ys, xs = np.nonzero(z[t_e:].any(0))
        box = (max(0, xs.min() - 20), max(0, ys.min() - 20), min(w, xs.max() + 20), min(h, ys.max() + 20))
        tsel = np.linspace(t_e, T - 1, 6).round().astype(int)
        tw = 256
        th = int(tw * (box[3] - box[1]) / (box[2] - box[0]))
        rows = ("S",) + ARMS
        im = Image.new("RGB", (40 + tw * 6, 18 + len(rows) * (th + 4)), "black")
        d = ImageDraw.Draw(im)
        d.text((4, 3), f"{i} frames {[int(t) for t in tsel]}", fill="white")
        for r_, a in enumerate(rows):
            y = 18 + r_ * (th + 4)
            d.text((4, y + th // 2 - 6), a, fill="yellow")
            for c_, t in enumerate(tsel):
                im.paste(Image.fromarray(v[a][t]).crop(box).resize((tw, th), Image.LANCZOS), (40 + c_ * tw, y))
        (O / "inspect").mkdir(parents=True, exist_ok=True)
        im.save(O / "inspect" / f"strip_{i}.jpg", quality=92)
        print("strip", i, flush=True)


def unblind(lfile="labels66.txt", ofile="labels66_unblind.json", only=None):
    from scipy.stats import binomtest
    key = json.load(open(O / "blind" / "key.json"))
    if only:
        key = {n: v for n, v in key.items() if v["id"] in only}
    met = json.load(open(O / "metrics.json"))
    lab = {}
    for ln in open(O / lfile):
        ln = ln.split("#")[0].strip()
        if not ln:
            continue
        n, L, rank, mot, art = (ln.split() + ["none"])[:5]
        if n not in key:
            continue
        arm = key[n][L]
        lab.setdefault(key[n]["id"], {})[arm] = {"rank": float(rank), "mot": mot, "art": art.split(",")}
    out = {"per_clip": lab, "pairs": {}, "arms": {}}
    assert len(lab) == len(key) and all(len(x) == 4 for x in lab.values()), "incomplete labels"
    for a in ARMS:
        arts = {}
        for x in lab.values():
            for t in x[a]["art"]:
                arts[t] = arts.get(t, 0) + 1
        dev = sum(x[a]["mot"] == "dev" and x["V"]["mot"] != "dev" for x in lab.values())
        ious = [met[i][a]["motion_iou_med"] for i in lab if met[i][a].get("motion_iou_med") is not None]
        out["arms"][a] = {"mean_rank": round(float(np.mean([x[a]["rank"] for x in lab.values()])), 2), "artifacts": arts,
                          "motion_dev_not_V": dev, "motion_iou_median": round(float(np.median(ious)), 3) if ious else None}
    for a, b in (("S85", "V"), ("S95", "V"), ("C", "V"), ("S85", "C"), ("S95", "C"), ("S95", "S85")):
        wv = sum(x[a]["rank"] < x[b]["rank"] for x in lab.values())
        lv = sum(x[a]["rank"] > x[b]["rank"] for x in lab.values())
        tv = len(lab) - wv - lv
        p = binomtest(wv, wv + lv, 0.5).pvalue if wv + lv else 1.0
        out["pairs"][f"{a}_vs_{b}"] = {"wins": wv, "losses": lv, "ties": tv, "net": wv - lv, "sign_p": round(float(p), 4)}
    for a in ("S85", "S95"):
        A, P = out["arms"][a], out["pairs"][f"{a}_vs_V"]
        follows = A["motion_dev_not_V"] <= 4 and (A["motion_iou_median"] or 0) >= 0.5
        verdict = ("ours cleaner" if follows and P["net"] >= 6 and P["sign_p"] < 0.05 else
                   "VPE cleaner" if -P["net"] >= 6 and P["sign_p"] < 0.05 else "no clear difference")
        attr = out["pairs"][f"{a}_vs_C"]["net"]
        out[f"rule_{a}"] = {"follows_motion": follows, "verdict": verdict, "net_vs_C": attr,
                            "gain_from_rerender": verdict == "ours cleaner" and attr >= 4}
    P = out["pairs"]["C_vs_V"]
    out["rule_C"] = "C cleaner" if P["net"] >= 6 and P["sign_p"] < 0.05 else "VPE cleaner" if -P["net"] >= 6 and P["sign_p"] < 0.05 else "no clear difference"
    json.dump(out, open(O / ofile, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_clip"}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    args = sys.argv[2:]
    if cmd == "prep":
        prep(set(args) if args else None)
    elif cmd == "zonesheet":
        zonesheet(args or [x[0] for x in PILOT])
    elif cmd == "evalgrid":
        evalgrid(args or [x[0] for x in MAIN])
    elif cmd == "metrics":
        metrics(args or [x[0] for x in MAIN])
    elif cmd == "sheets":
        sheets(args or [x[0] for x in MAIN])
    elif cmd == "unblind":
        unblind()
    elif cmd == "unblind_extra":
        # (1) corrected recount: rows whose only blind note was the small dark shapes on the ramp wall right of the
        #     sofa, which are real scene content (present in S and V; checked after unblinding), set to the sheet's best
        #     rank; (2) post-hoc split (not pre-registered): real-balls (VPE output 1280x720) vs synthetic (768x432)
        unblind("labels66_corrected.txt", "labels66_unblind_corrected.json")
        rb = {x[0] for x in MAIN if x[1] == "real-balls"}
        unblind("labels66_corrected.txt", "labels66_split_real.json", rb)
        unblind("labels66_corrected.txt", "labels66_split_synthetic.json", {x[0] for x in MAIN} - rb)
    elif cmd == "pilotstrip":
        pilotstrip(args or [x[0] for x in PILOT])
    elif cmd == "captions":
        for i, it in ITEMS.items():
            print(i, "|", caption(it))
