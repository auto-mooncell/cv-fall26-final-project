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
        d = (np.abs(a - b).max(-1) > 28).astype(np.uint8)
        m[t] = cv2.morphologyEx(d, cv2.MORPH_OPEN, k) > 0
    u = np.zeros_like(m)
    for t in range(t_e, T):
        u[t] = m[max(t_e, t - 3):t + 4].any(0)
        if poly[t] is not None:
            pm = np.zeros((360, 640), np.uint8)
            cv2.fillPoly(pm, [poly[t]], 1)
            u[t] |= pm > 0
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    for t in range(t_e, T):
        u[t] = cv2.dilate(u[t].astype(np.uint8), kd) > 0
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


def load_pair(it):
    i, sc, kind, vp, t_e, obj = it
    S, fs = read(D / SRC[sc])
    V, fv = read(D / vp)
    assert len(S) == len(V), (i, len(S), len(V))
    assert abs(fs - fv) < 0.01, (i, fs, fv)
    return S, V, fs


def prep(only=None):
    import cv2
    rep = {}
    for i, it in ITEMS.items():
        if only and i not in only:
            continue
        _, sc, kind, vp, t_e, obj = it
        o = O / "inputs" / i
        S, V, fps = load_pair(it)
        T = len(S)
        S3, V3 = rs(S, 640, 360), rs(V, 640, 360)
        z = zone_of(S3, V3, t_e, polygons(sc, obj, T, 640, 360))
        z7 = np.stack([cv2.resize(f.astype(np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST) > 0 for f in z])
        S7, V7 = rs(S, W, Hh), rs(V, W, Hh)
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
                "psnr_V_vs_S_after": round(float(np.mean(post)), 2)}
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
        write(e / "C.mp4", comp(Se, V, ze, 4.0 * w / W), fps, "10")
        for a in ("S85", "S95"):
            g, _ = read(O / f"h3_{a}" / f"{i}.mp4")
            write(e / f"{a}.mp4", rs(g[:m['T']], w, h), fps, "10")
        print("evalgrid", i, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    args = sys.argv[2:]
    if cmd == "prep":
        prep(set(args) if args else None)
    elif cmd == "zonesheet":
        zonesheet(args or [x[0] for x in PILOT])
    elif cmd == "evalgrid":
        evalgrid(args or [x[0] for x in MAIN])
    elif cmd == "captions":
        for i, it in ITEMS.items():
            print(i, "|", caption(it))
