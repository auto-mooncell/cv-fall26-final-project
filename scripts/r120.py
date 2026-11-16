"""Round 120 (pre-registered in RESEARCH.md): the current workflow Z and its ablations on round-69 set R (64 fixed-camera
removals), one labelling session.
  prep (CPU, cosmos25 + cv):  region per item (round-82 rule, identity homographies) -> runs/r120/zones/<it>.npz;
                              input dirs runs/r120/inputs_{Z,Lr,S,I}/<it>; runs/r120/route.json; tracks link for baselines
  base minimax|rose (GPU):    MiniMax-Remover seeds 2 / 3 on the 28 MiniMax items, ROSE seed 42 on all 64
                              -> runs/r120/{minimax,rose}/r69_<it>__s<seed>.npz (r51_common runners unchanged)
  manifest (CPU):             runs/r120/manifest.json: arm -> seed -> item -> npz path (identical outputs share a path)
Arms: Z (route; render = region + round-69 prompt), Zr (no region = round-69 L render), S (region + state line only),
I (region + instruction only), G (every item region-rendered), baselines MM / EE / K / ROSE (seed 42), N (source)."""
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
O = R / "runs/r120"
S69 = R / "runs/r69/rm"
SEEDS = (42, 2, 3)


def route():
    d = json.load(open(R / "runs/r74/route_r69.json"))
    return {k: ("render" if v["route"] == "L" else "minimax") for k, v in d.items() if "route" in v}


def link(dst, src):
    if not dst.exists() and not dst.is_symlink():
        os.symlink(os.path.realpath(src), dst)


def prep():
    import cv2
    from scipy import ndimage
    sys.path.insert(0, str(R / "scripts"))
    import r51_common as C
    items = json.load(open(S69 / "items.json"))
    rt = route()
    assert len(rt) == 64 and sum(v == "render" for v in rt.values()) == 36, rt
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k41 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    for d in ("zones", "inputs_Z", "inputs_Lr", "inputs_S", "inputs_I"):
        (O / d).mkdir(parents=True, exist_ok=True)
    link(O / "tracks", S69 / "tracks")
    info = {}
    for it, how in sorted(rt.items()):
        v = items[it]
        src = np.load(S69 / "edit" / it / "src.npy")
        T, Hh, W = src.shape[:3]
        meta = json.load(open(S69 / "inputs_L" / it / "meta.json"))
        t_e = int(meta["t_e"])
        f = src.astype(np.float32)
        U = np.zeros((Hh, W), bool)
        for k in range(max(t_e, 2), T):
            mv = np.abs(f[k] - f[k - 2]).mean(-1) > 25
            lab, n = ndimage.label(mv)
            if n:
                sz = ndimage.sum(mv, lab, range(1, n + 1))
                U |= np.isin(lab, 1 + np.nonzero(sz >= 60)[0])
        E = np.zeros((Hh, W), bool)
        x0, y0, x1, y1 = v["box"]
        E[y0:y1, x0:x1] = True

        def back(Zr):
            z = np.zeros((T, 360, 640), bool)
            zz = cv2.resize(Zr, (640, 360), interpolation=cv2.INTER_NEAREST) > 0
            z[t_e:] = zz
            return z
        z = back(cv2.dilate((U | E).astype(np.uint8), k25))
        how_z = "moving"
        if z[t_e:].mean() > 0.6:
            tz = np.load(S69 / "tracks" / "orig" / f"r69_{it}__s0.npz")
            Ut = np.zeros((Hh, W), bool)
            for nm in ("key", "removed"):
                if f"{nm}__mask" not in tz.files:
                    continue
                mk = np.unpackbits(tz[f"{nm}__mask"], axis=1)[:, :360 * 640].reshape(-1, 360, 640)
                for k in range(t_e, min(T, len(mk))):
                    Ut |= cv2.resize(mk[k].astype(np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST) > 0
            z = back(cv2.dilate((Ut | E).astype(np.uint8), k41))
            how_z = "tracks"
        np.savez_compressed(O / "zones" / f"{it}.npz", zone=np.packbits(z.reshape(-1)))
        info[it] = {"route": how, "side": v["side"], "t_e": t_e, "zone_frac": round(float(z[t_e:].mean()), 3),
                    "zone_from": how_z}
        link(O / "inputs_Z" / it, S69 / "inputs_L" / it)
        if how == "render":
            link(O / "inputs_Lr" / it, S69 / "inputs_L" / it)
            full = {k: dict(v, round="r69", item=it, rdir=str(S69)) for k, v in [(it, v)]}[it]
            for arm, text in (("S", state(it)), ("I", C.instruction(full))):
                d = O / f"inputs_{arm}" / it
                d.mkdir(exist_ok=True)
                for fn in ("none.mp4", "src.mp4", "meta.json"):
                    link(d / fn, S69 / "inputs_L" / it / fn)
                (d / "prompt.txt").write_text(text)
                info[it][arm] = text
        print(it, info[it], flush=True)
    json.dump(info, open(O / "route.json", "w"), indent=1)
    print("prep done", len(info), flush=True)


def state(it):
    cp = json.load(open(S69 / "caption.json"))
    return "A fixed camera films the following scene. " + cp.get(it, "").strip()


def base(m):
    sys.path.insert(0, str(R / "scripts"))
    import r51_common as C
    C.O = O
    C.ROUNDS = {"r69": S69}
    rt = route()
    _items = C.items
    if m == "minimax":
        C.SEEDS = (2, 3)
        C.items = lambda: {k: v for k, v in _items().items() if not v.get("dropped") and rt[v["item"]] == "minimax"}
        script = "r57_minimax.py"
    else:
        C.SEEDS = (42,)
        C.items = lambda: {k: v for k, v in _items().items() if not v.get("dropped")}
        script = "r67_rose.py"
    sys.argv = [script]
    runpy.run_path(str(R / "scripts" / script), run_name="__main__")


def manifest():
    rt = route()
    P = lambda p: str(p) if Path(p).exists() else None  # noqa: E731
    man = {}
    for s in SEEDS:
        for it, how in rt.items():
            mm = S69 / "minimax" / f"r69_{it}__s42.npz" if s == 42 else O / "minimax" / f"r69_{it}__s{s}.npz"
            z = O / "h3_Z" / f"{it}__f3_s{s}.npz"
            zr = (S69 / "h3_L" if s == 42 else O / "h3_Lr") / f"{it}__f3_s{s}.npz"
            row = {"Z": z if how == "render" else mm, "G": z,
                   "Zr": zr if how == "render" else mm,
                   "S": O / "h3_S" / f"{it}__f3_s{s}.npz" if how == "render" else mm,
                   "I": O / "h3_I" / f"{it}__f3_s{s}.npz" if how == "render" else mm}
            if s == 42:
                row.update({"MM": mm, "EE": S69 / "effecterase" / f"r69_{it}__s42.npz",
                            "K": S69 / "kiwi" / f"r69_{it}__s42.npz", "ROSE": O / "rose" / f"r69_{it}__s42.npz"})
            for arm, p in row.items():
                man.setdefault(arm, {}).setdefault(str(s), {})[it] = P(p)
    json.dump(man, open(O / "manifest.json", "w"), indent=1)
    miss = {a: sum(v is None for sd in d.values() for v in sd.values()) for a, d in man.items()}
    print("missing", miss, flush=True)
    return miss


if __name__ == "__main__":
    {"prep": prep, "manifest": manifest}.get(sys.argv[1], lambda: base(sys.argv[2]))()
