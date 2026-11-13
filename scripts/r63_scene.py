"""Round 63 H: the VLM reads the scene's static structure for the calibrated engine (the light counterpart of
VideoPhysEdit's reconstruction). Qwen3-VL-32B sees two source frames with the bodies marked and returns, in frame-0 pixels,
  barriers: polylines along the base of anything a moving object could bounce off (rails, walls, box sides, ...)
  zones:    polygons of surface regions where rolling / sliding resistance differs (rug, carpet, felt, ...)
They are lifted onto the support surface with the frame-0 GT camera (oracle, like E3) and added to round 62's engine:
static segments with one fitted wall restitution, and one fitted deceleration multiplier per zone. Everything else is E3d.
  gen SHARD NSH      -> runs/r63/scene/raw/s<seed>/<scene>.json        (vLLM, GPU)
  sheet              -> runs/r63/scene/sheet.jpg                         (barriers / zones drawn, for inspection)
  eng [ids]          -> runs/r63/eng_h.json, runs/r63/s63_h.json          (CPU)"""
import json
import os
import re
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r63"
SEEDS = (0, 1, 2)
MODEL = "/path/to/.huggingface/hub/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb"
VIN = R / "runs/r62/vlm/inputs/V2"


def scenes():
    """scene -> one V2 input id of that scene (same source clip for every edit of a scene)."""
    out = {}
    for p in sorted(VIN.glob("*.json")):
        m = json.load(open(p))
        out.setdefault(m["scene"], m["id"])
    return out


PROMPT = (
    "These are two frames (frame 0 and the middle frame) of a 1280x720 video of objects moving on a surface (images "
    "shown at 960x540; give coordinates in the original 1280x720 pixels of FRAME 0). The moving objects are marked by "
    "magenta dots with ids.\n\nDescribe the static structure that can change how these objects move ON their supporting "
    "surface:\n1. barriers: anything standing on or bounding that surface that a sliding or rolling object would bump "
    "into or bounce off (rails, walls, the sides of a box or chest, a raised table edge, other furniture). Give each as a "
    "polyline of 2-6 points traced along its BASE, where it meets the surface the objects move on.\n2. zones: regions of "
    "that surface where rolling or sliding resistance is clearly different (a rug, carpet, mat, felt or rough patch), as "
    "a polygon of 3-8 points, with \"friction\": \"higher\" or \"lower\" relative to the rest of the surface.\nOnly list "
    "structures that are visible and that an object could plausibly reach. Ignore anything above the objects (shelves, "
    "lamps) and the ground far from them. Use empty lists if there are none.\n\nAnswer with one JSON object inside "
    "```json ... ```: {\"barriers\": [{\"name\": str, \"points\": [[x, y], ...]}], \"zones\": [{\"name\": str, "
    "\"polygon\": [[x, y], ...], \"friction\": \"higher\"|\"lower\"}]}")


def gen():
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    sys.path.insert(0, str(R / "scripts"))
    import r62_vlm as V
    shard, nsh = int(sys.argv[2]), int(sys.argv[3])
    proc = AutoProcessor.from_pretrained(MODEL)
    llm = LLM(MODEL, max_model_len=16384, limit_mm_per_prompt={"image": 2}, gpu_memory_utilization=0.88, seed=0)
    jobs = [(s, sc, i) for sc, i in sorted(scenes().items())[shard::nsh] for s in SEEDS
            if not (O / "scene/raw" / f"s{s}" / f"{sc}.json").exists()]
    reqs, sps = [], []
    for s, sc, i in jobs:
        _, fr, fidx, _, _ = V.load_in("V2", i)
        ims = [Image.fromarray(fr[0]), Image.fromarray(fr[len(fr) // 2])]
        content = [{"type": "text", "text": "Frame 0:"}, {"type": "image"}, {"type": "text", "text": f"Frame {int(fidx[len(fr) // 2])}:"},
                   {"type": "image"}, {"type": "text", "text": PROMPT}]
        txt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        reqs.append({"prompt": txt, "multi_modal_data": {"image": ims}})
        sps.append(SamplingParams(temperature=0.7, top_p=0.9, max_tokens=1500, seed=1000 * s + zlib.crc32(sc.encode()) % 997))
    outs = llm.generate(reqs, sps) if reqs else []
    for (s, sc, i), o in zip(jobs, outs):
        d = O / "scene/raw" / f"s{s}"
        d.mkdir(parents=True, exist_ok=True)
        json.dump({"scene": sc, "seed": s, "text": o.outputs[0].text}, open(d / f"{sc}.json", "w"))
    print("done", len(jobs), flush=True)


def parse(text):
    m = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)
    if not m:
        return {"barriers": [], "zones": []}
    try:
        d = json.loads(m[-1])
    except Exception:  # noqa: BLE001
        try:
            d = json.loads(re.sub(r",\s*([\]}])", r"\1", m[-1]))
        except Exception:  # noqa: BLE001
            return {"barriers": [], "zones": []}
    ok = lambda P, n: isinstance(P, list) and len(P) >= n and all(isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(c, (int, float)) for c in p) for p in P)  # noqa: E731
    return {"barriers": [b for b in d.get("barriers", []) if isinstance(b, dict) and ok(b.get("points"), 2)],
            "zones": [z for z in d.get("zones", []) if isinstance(z, dict) and ok(z.get("polygon"), 3)]}


def sheet():
    import cv2
    import r62_vlm as V
    tiles = []
    for sc, i in sorted(scenes().items()):
        _, fr, _, _, _ = V.load_in("V2", i)
        im = fr[0].copy()
        for s, col in zip(SEEDS, ((255, 60, 60), (60, 255, 60), (60, 160, 255))):
            f = O / "scene/raw" / f"s{s}" / f"{sc}.json"
            if not f.exists():
                continue
            g = parse(json.load(open(f))["text"])
            for b in g["barriers"]:
                p = (np.array(b["points"], float) * 0.75).astype(int)
                cv2.polylines(im, [p], False, col, 2)
            for z in g["zones"]:
                p = (np.array(z["polygon"], float) * 0.75).astype(int)
                cv2.polylines(im, [p], True, col, 1)
        cv2.putText(im, sc, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(cv2.resize(im, (480, 270)))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[k:k + 4], 1) for k in range(0, len(tiles), 4)]
    cv2.imwrite(str(O / "scene/sheet.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------- engine with barriers / zones
def lift(px, c2w, f, W, H, zs):
    """frame-0 pixels -> world xy on the plane z = zs (Blender camera: looks down -Z, +Y up)."""
    px = np.asarray(px, float)
    d = np.stack([(px[:, 0] - W / 2) / f, -(px[:, 1] - H / 2) / f, -np.ones(len(px))], 1)
    d = d @ c2w[:3, :3].T
    o = c2w[:3, 3]
    t = (zs - o[2]) / d[:, 2]
    p = o + t[:, None] * d
    bad = (t <= 0) | ~np.isfinite(t)
    p[bad] = np.nan
    return p[:, :2]


def inpoly(pt, poly):
    x, y = pt
    n, ins = len(poly), False
    for k in range(n):
        x1, y1 = poly[k]
        x2, y2 = poly[(k + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            ins = not ins
    return ins


def make_scene_cls():
    import r62_engine as E

    class HScene(E.Scene):
        def __init__(self, xy, rw, t_e, T, segs, zones):
            super().__init__(xy, rw, t_e, T)
            self.segs, self.zones = segs, zones
            self.n0 = self.n
            self.n += 1 + len(zones)  # wall restitution, one log decel multiplier per zone

        def x0(self):
            x = np.zeros(self.n)
            x[:self.n0] = super().x0()[:self.n0]
            x[self.n0] = 0.5
            for k, z in enumerate(self.zones):
                x[self.n0 + 1 + k] = np.log(3.0) if z["friction"] == "higher" else np.log(1 / 3.0)
            return x

        def params(self, x):
            P = super().params(x)
            P["_wall"] = float(np.clip(x[self.n0], 0, 1))
            P["_zone"] = [float(np.exp(np.clip(v, -4, 4))) for v in x[self.n0 + 1:]]
            return P

        def sim(self, P):
            import pymunk
            sp = pymunk.Space()
            sp.collision_slop = 0.01
            for a, b in self.segs:
                s = pymunk.Segment(sp.static_body, tuple((a * E.U).tolist()), tuple((b * E.U).tolist()), 0.3)
                s.elasticity, s.friction = P["_wall"], 0.0
                sp.add(s)
            bod = {}
            for b in self.b:
                body = pymunk.Body(P[b]["m"], float("inf"))
                body.position = tuple((self.xy[b][self.t_e] * E.U).tolist())
                c = pymunk.Circle(body, self.rw[b] * E.U)
                c.elasticity, c.friction = P[b]["e"], 0.0
                sp.add(body, c)
                bod[b] = body
            out = {b: np.full((self.T, 2), np.nan) for b in self.b}
            for b in self.b:
                out[b][self.t_e] = self.xy[b][self.t_e]
            dt = 1.0 / E.FPS / E.SUB
            for t in range(self.t_e, self.T - 1):
                for b in self.b:
                    if b in self.launch and self.launch[b][0] > t:
                        bod[b].position = tuple((self.xy[b][t] * E.U).tolist())
                        bod[b].velocity = (0.0, 0.0)
                    elif b in self.launch and self.launch[b][0] == t:
                        bod[b].velocity = tuple((P[b]["v0"] * E.U).tolist())
                for _ in range(E.SUB):
                    sp.step(dt)
                    for b in self.b:
                        v = np.array(bod[b].velocity)
                        s = np.linalg.norm(v)
                        if s > 0:
                            mul = 1.0
                            if self.zones:
                                pos = np.array(bod[b].position) / E.U
                                for k, z in enumerate(self.zones):
                                    if inpoly(pos, z["poly"]):
                                        mul *= P["_zone"][k]
                            bod[b].velocity = tuple((v * max(0.0, 1 - P[b]["decel"] * mul * E.U * dt / s)).tolist())
                for b in self.b:
                    out[b][t + 1] = np.array(bod[b].position) / E.U
            return out
    return HScene


def geometry(sc, seed, a):
    """VLM barriers / zones of a scene (one seed) lifted to the support surface with the frame-0 GT camera."""
    f = O / "scene/raw" / f"s{seed}" / f"{sc}.json"
    g = parse(json.load(open(f))["text"]) if f.exists() else {"barriers": [], "zones": []}
    c2w = np.linalg.inv(a["w2c"][0])
    t_e = a["t_e"]
    zs = np.nanmedian([v["p"][t_e, 2] - a["rw"][b] for b, v in a["Ps"].items() if not np.isnan(v["p"][t_e, 2])])
    segs, zones = [], []
    for b in g["barriers"]:
        p = lift(b["points"], c2w, a["f"], a["W"], a["H"], zs)
        for k in range(len(p) - 1):
            if not (np.isnan(p[k]).any() or np.isnan(p[k + 1]).any()) and np.linalg.norm(p[k + 1] - p[k]) < 50:
                segs.append((p[k], p[k + 1]))
    for z in g["zones"]:
        p = lift(z["polygon"], c2w, a["f"], a["W"], a["H"], zs)
        if not np.isnan(p).any():
            zones.append({"poly": [tuple(q) for q in p], "friction": z.get("friction", "higher")})
    return segs, zones, len(g["barriers"]), len(g["zones"])


def item(args):
    i, e = args
    import r61
    import r62_engine as E
    try:
        a = E.a3_inputs(i, e)
        t_e, T, Ps = a["t_e"], a["T"], a["Ps"]
        xy = {b: v["p"][:T, :2] for b, v in Ps.items()}
        noedit = {b: u[0] for b, u in a["uvs"].items()}
        lab = a["lab"]
        HS = make_scene_cls()
        res = {"scene": e["scene"], "prop": a["prop"], "per_seed": []}

        def proj(pr):
            o = {}
            for b, q in pr.items():
                z = Ps[b]["p"][:T, 2].copy()
                z = np.where(np.isnan(z), np.nanmedian(z) if (~np.isnan(z)).any() else 0.0, z)
                p3 = np.concatenate([q, z[:, None]], 1)
                o[b] = np.where(np.isnan(q[:, :1]), np.nan, r61.project(np.nan_to_num(p3), a["w2c"][:T], a["f"], a["W"], a["H"])[0])
                o[b][:t_e] = noedit[b][:t_e]
            return o
        for s in SEEDS:
            segs, zones, nb, nz = geometry(e["scene"], s, a)
            sc = HS(xy, a["rw"], t_e, T, segs, zones)
            x, l1, l0 = E.fit(sc, maxfev=3000)
            P = sc.params(x)
            rep = sc.sim(P)
            Q = E.edit_params({b: v for b, v in P.items() if not b.startswith("_")}, a["tg"], a["prop"], a["fac"] or 1.0)
            Q.update({k: v for k, v in P.items() if k.startswith("_")})
            ed = sc.sim(Q)
            src = {b: xy[b] for b in sc.b}
            srcl = {b: noedit[b] for b in lab}
            res["per_seed"].append({"EH3": r61.tpes(proj(ed), noedit, lab, t_e, T), "EH3d": r61.tpes(proj(r61.dlt(src, ed, rep)), noedit, lab, t_e, T),
                                    "replay_err_px": round(r61.score(proj(rep), srcl, t_e, T) * 1280, 1),
                                    "n_barriers": nb, "n_segs": len(segs), "n_zones": nz, "fit_cm": [round(l0 * 100, 2), round(l1 * 100, 2)]})
        for k in ("EH3", "EH3d", "replay_err_px"):
            v = [p[k] for p in res["per_seed"] if p[k] is not None]
            res[k] = round(float(np.mean(v)), 3) if v else None
        return i, res
    except Exception as ex:  # noqa: BLE001
        import traceback
        return i, {"scene": e["scene"], "error": repr(ex)[:300], "tb": traceback.format_exc()[-800:]}


def eng():
    import r60
    only = sys.argv[2:]
    items = [(i, e) for i, e in r60.manifest().items() if e["edit_kind"] == "SET" and (not only or i in only)]
    rows = {}
    with Pool(int(os.environ.get("NPROC", "16"))) as pool:
        for i, r in pool.imap_unordered(item, items):
            rows[i] = r
            print(i, {k: v for k, v in r.items() if k not in ("per_seed", "tb")}, flush=True)
    if only:
        return
    json.dump(rows, open(O / "eng_h.json", "w"), indent=1)
    summary(rows)


def summary(rows=None):
    import r61
    rows = rows or json.load(open(O / "eng_h.json"))
    E62 = json.load(open(R / "runs/r62/engine.json"))
    lad = json.load(open(R / "runs/r61/ladder.json"))
    rng = np.random.default_rng(63)
    dev = [("ball_box_rebound", "soft_push"), ("dining", "heavy_cup"), ("air_hockey", "grippy"), ("air_hockey", "soft_push"),
           ("bowling", "light_ball"), ("table_marble", "soft_push"), ("toy_car", "soft_push"), ("dining", "soft_push")]
    isdev = lambda i: any(s in i.split("__")[0] and c in i for s, c in dev)  # noqa: E731
    res = {"errors": sorted(i for i, r in rows.items() if "error" in r)}
    for sub, sel in (("all", lambda i: True), ("heldout", lambda i: not isdev(i)),
                     ("planar", lambda i: not lad[i].get("vertical")), ("vertical", lambda i: bool(lad[i].get("vertical")))):
        ids = [i for i, r in rows.items() if r.get("EH3d") is not None and E62.get(i, {}).get("E3d") is not None and sel(i)]
        if not ids:
            continue
        res[sub] = {"n": len(ids), "EH3": round(float(np.mean([rows[i]["EH3"] for i in ids])), 3),
                    "EH3d": round(float(np.mean([rows[i]["EH3d"] for i in ids])), 3),
                    "E3d": round(float(np.mean([E62[i]["E3d"] for i in ids])), 3)}
        res[f"{sub}_EH3d-E3d"] = r61.boot([rows[i]["EH3d"] - E62[i]["E3d"] for i in ids], rng)
        res[f"{sub}_EH3d"] = r61.boot([rows[i]["EH3d"] for i in ids], rng)
        res[f"{sub}_EH3d_per_seed"] = [round(float(np.mean([rows[i]["per_seed"][s]["EH3d"] for i in ids
                                                              if rows[i]["per_seed"][s]["EH3d"] is not None])), 3) for s in range(len(SEEDS))]
    sc = {}
    for i, r in rows.items():
        if r.get("EH3d") is not None and E62.get(i, {}).get("E3d") is not None:
            sc.setdefault(r["scene"], []).append((E62[i]["E3d"], r["EH3d"], r["replay_err_px"], E62[i]["replay_err_px"]))
    res["by_scene"] = {k: {"n": len(v), "E3d": round(float(np.mean([x[0] for x in v])), 2), "EH3d": round(float(np.mean([x[1] for x in v])), 2),
                           "rep": round(float(np.mean([x[2] for x in v])), 1), "rep62": round(float(np.mean([x[3] for x in v])), 1)}
                       for k, v in sorted(sc.items())}
    for k, v in res.items():
        print(k, v, flush=True)
    json.dump(res, open(O / "s63_h.json", "w"), indent=1)


if __name__ == "__main__":
    {"gen": gen, "sheet": sheet, "eng": eng, "summary": summary}[sys.argv[1]]()
