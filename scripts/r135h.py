"""Round 135h (11-17, human pages should use edits whose effect is clearly visible; before any page is built):
items pass the source-side visibility filter of runs/r135/vis.json (object area at frame 11 >= 1 % of the frame; mover
displacement >= 15 % of the frame width where there is a mover); pages sampled at random among passing items; the
workflow rows are the FINAL method (router v2: region render where v2 renders, MiniMax otherwise).
 page 1 (p01-p16, rng 13501): set-R removals, 12 hit + 4 null; rows ours, MiniMax, ROSE, VOID, EffectErase, Kiwi, source
 page 2: a01-a10 moving-camera additions (rng 13502, 5 + 5 from rounds 58f / 69): ours CF, Kiwi, VACE, source
         b01-b08 moving-camera removals (rng 13503, 6 hit + 2 null): ours (v2), MiniMax, ROSE, VOID, source
         c01-c08 consequential additions (rng 13504): ours, Kiwi, VACE, Copy, source
 letters shuffled per page (rng 13505); identical files shown once. -> runs/r135h/package/, items1.json, items2.json,
 key.json (never published)."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import r134h as A  # noqa: E402
R = Path("/path/to/project"); O = R / "runs/r135h"; RUN = R / "runs"
vis = json.load(open(RUN / "r135/vis.json"))
SRC = "__source__"


def ok(k):
    return vis[k]["area"] >= 0.01 and (vis[k]["disp"] is None or vis[k]["disp"] >= 0.15)


def load(p, src):
    if p == SRC:
        return src
    p = str(p)
    if p.endswith(".npy"):
        return np.load(p)
    z = np.load(p)
    return z["gen"] if "gen" in z.files else z[z.files[0]]


def v2(ct, v1, it):
    x = ct[it]
    return (x["d0.3"]["run"] >= 2) if x["key"] else bool(v1[it]["hit"])


def page(name, rows, src, inp, fps, meta, keyrec, rngL):
    files = sorted(rows)
    rngL.shuffle(files)
    d = O / "package" / name
    d.mkdir(parents=True, exist_ok=True)
    A.mp4(src, d / "orig.mp4", fps)
    if inp is not None:
        A.mp4(inp, d / "input.mp4", fps)
    keyrec[name] = dict(meta, letters={})
    for j, f in enumerate(files):
        L = chr(65 + j)
        keyrec[name]["letters"][L] = rows[f]
        A.mp4(load(f, src), d / f"{L}.mp4", fps)
    return [chr(65 + j) for j in range(len(files))]


def main():
    key, p1, p2 = {}, [], []
    rngL = random.Random(13505)
    # page 1: set-R removals
    S69 = RUN / "r69/rm"
    it69 = json.load(open(S69 / "items.json"))
    ct = json.load(open(RUN / "r128/contact_r69.json"))
    v1 = json.load(open(RUN / "r74/route_r69.json"))
    pas = sorted(i for i in it69 if not it69[i].get("dropped") and ok(f"r69/{i}"))
    rng = random.Random(13501)
    hit = [i for i in pas if it69[i]["side"] == "hit"]
    null = [i for i in pas if it69[i]["side"] == "null"]
    rng.shuffle(hit); rng.shuffle(null)
    pick = hit[:12] + null[:4]
    rng.shuffle(pick)
    for k, it in enumerate(pick):
        z = RUN / "r120/h3_Z" / f"{it}__f3_s42.npz" if v2(ct, v1, it) else S69 / "minimax" / f"r69_{it}__s42.npz"
        files = {"Z": z, "MM": S69 / "minimax" / f"r69_{it}__s42.npz", "ROSE": RUN / "r120/rose" / f"r69_{it}__s42.npz",
                 "VOID": RUN / "r125/void" / f"r69_{it}__s42.npz", "EE": S69 / "effecterase" / f"r69_{it}__s42.npz",
                 "K": S69 / "kiwi" / f"r69_{it}__s42.npz"}
        rows = {}
        for a, f in files.items():
            assert Path(f).exists(), f
            rows.setdefault(str(f), []).append(a)
        rows[SRC] = ["N"]
        src = np.load(S69 / "edit" / it / "src.npy")
        none = np.load(S69 / "edit" / it / "none.npy")
        name = f"p{k + 1:02d}"
        L = page(name, rows, src, none, 24, {"item": it, "set": "r69", "side": it69[it]["side"]}, key, rngL)
        w = it69[it]["words"]
        p1.append({"page": name, "edit": w[0].upper() + w[1:].rstrip("."), "side": it69[it]["side"], "expected": it69[it]["O"], "letters": L})
        print(name, it, len(L), flush=True)
    # page 2 A: moving-camera additions
    rng = random.Random(13502)
    pickA = []
    for st, base, cf in (("r58f", RUN / "r58f", RUN / "r58g/CF"), ("r69a", RUN / "r69/add", RUN / "r69/add/CF")):
        ids = sorted(i for i in json.load(open(base / "items.json")) if ok(f"{st}/{i}"))
        rng.shuffle(ids)
        pickA += [(st, base, cf, i) for i in ids[:5]]
    rng.shuffle(pickA)
    for k, (st, base, cf, it) in enumerate(pickA):
        v = json.load(open(base / "items.json"))[it]
        rows = {str(cf / f"{it}.npz"): ["CF"], str(base / "K" / f"{it}.npz"): ["K"],
                str(RUN / "r133/vace" / f"{it}__s42.npz"): ["VACE"], SRC: ["N"]}
        src = np.load(base / "src" / f"{it}.npy")
        fps = round(float(v.get("fps", 15)))
        name = f"a{k + 1:02d}"
        L = page(name, rows, src, None, fps, {"item": it, "set": st, "side": "add"}, key, rngL)
        p2.append({"page": name, "edit": v["prompt"].rstrip("."), "side": "add",
                   "expected": f"The {v['obj']} appears as asked, rests on its surface and stays fixed in the scene as the camera moves; everything else is unchanged.",
                   "letters": L, "noinput": True})
        print(name, it, flush=True)
    # page 2 B: moving-camera removals
    it73 = json.load(open(RUN / "r73/items.json"))
    ct73 = json.load(open(RUN / "r128/contact_r73.json"))
    v173 = json.load(open(RUN / "r74/route_r73.json"))
    pas = sorted(i for i in ct73 if ok(f"r73/{i}"))
    rng = random.Random(13503)
    hit = [i for i in pas if it73[i]["side"] == "hit"]
    null = [i for i in pas if it73[i]["side"] == "null"]
    rng.shuffle(hit); rng.shuffle(null)
    pickB = hit[:6] + null[:2]
    rng.shuffle(pickB)
    for k, it in enumerate(pickB):
        mm = RUN / "r73/minimax" / f"r73_{it}__s42.npz"
        if v2(ct73, v173, it):
            w_ = RUN / "r73" / ("h3_Z" if v173[it].get("route") == "L" else "h3_L") / f"{it}__f3_s42.npz"
        else:
            w_ = mm
        rows = {}
        for a, f in (("W", w_), ("MM", mm), ("ROSE", RUN / "r73/rose" / f"r73_{it}__s42.npz"), ("VOID", RUN / "r73/void" / f"r73_{it}__s42.npz")):
            assert Path(f).exists(), f
            rows.setdefault(str(f), []).append(a)
        rows[SRC] = ["N"]
        src = np.load(RUN / "r73/edit" / it / "src.npy")
        none = np.load(RUN / "r73/edit" / it / "none.npy")
        name = f"b{k + 1:02d}"
        L = page(name, rows, src, none, 24, {"item": it, "set": "r73", "side": it73[it]["side"]}, key, rngL)
        w = it73[it]["words"]
        p2.append({"page": name, "edit": w[0].upper() + w[1:].rstrip("."), "side": it73[it]["side"], "expected": it73[it]["O"], "letters": L})
        print(name, it, flush=True)
    # page 2 C: consequential additions
    it131 = json.load(open(RUN / "r131/items.json"))
    pas = sorted(i for i in it131 if ok(f"r131/{i}"))
    rng = random.Random(13504)
    rng.shuffle(pas)
    for k, it in enumerate(pas[:8]):
        rows = {str(RUN / "r131/h3_L" / f"{it}__f3_s42.npz"): ["L"], str(RUN / "r131/kiwi" / f"r131_{it}__s42.npz"): ["K"],
                str(RUN / "r131/vace" / f"r131_{it}__s42.npz"): ["VACE"], str(RUN / "r131/edit" / it / "none.npy"): ["COPY"], SRC: ["N"]}
        src = np.load(RUN / "r131/edit" / it / "src.npy")
        name = f"c{k + 1:02d}"
        L = page(name, rows, src, None, 24, {"item": it, "set": "r131", "side": "on"}, key, rngL)
        w = it131[it]["words"]
        p2.append({"page": name, "edit": w[0].upper() + w[1:], "side": "add, in path", "expected": it131[it]["O"], "letters": L, "noinput": True})
        print(name, it, flush=True)
    json.dump(p1, open(O / "package" / "items1.json", "w"), indent=1, ensure_ascii=False)
    json.dump(p2, open(O / "package" / "items2.json", "w"), indent=1, ensure_ascii=False)
    json.dump(key, open(O / "key.json", "w"), indent=1)
    print("page1", len(p1), "page2", len(p2))


if __name__ == "__main__":
    main()
