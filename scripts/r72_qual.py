"""Round 72: the qualitative consequence of PCVE parameter edits (SET) and deletes.
  qgen SHARD NSH   Q0 arm: Qwen3-VL-32B qualitative outcome per object (vLLM, GPU)   -> runs/r72/raw/s<seed>/<id>.json
  eng              engine E3d / ED3d tracks (CPU)                                    -> runs/r72/eng/<id>.npz
  score            direction / magnitude / who hits for every arm                    -> runs/r72/rows.json, runs/r72/s72.json"""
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
O = R / "runs/r72"
VI = R / "runs/r62/vlm"
SEEDS = (0, 1, 2)
MIN_PX, DIRS = 20.0, {"none": (0, 0), "left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1),
                      "up-left": (-1, -1), "up-right": (1, -1), "down-left": (-1, 1), "down-right": (1, 1)}
AMT = {"small": 40.0, "medium": 150.0, "large": 400.0}
DEV = [("ball_box_rebound", "soft_push"), ("dining", "heavy_cup"), ("air_hockey", "grippy"), ("air_hockey", "soft_push"),
       ("bowling", "light_ball"), ("table_marble", "soft_push"), ("toy_car", "soft_push"), ("dining", "soft_push")]
isdev = lambda i: any(s in i.split("__")[0] and c in i for s, c in DEV)  # noqa: E731


def load_in(arm, i, frames=False):
    z = np.load(VI / "inputs" / arm / f"{i}.npz")
    meta = json.load(open(VI / "inputs" / arm / f"{i}.json"))
    trk = {k[5:]: z[k].astype(np.float64) for k in z.files if k.startswith("trk__")}
    lab = {k[5:]: z[k].astype(np.float64) for k in z.files if k.startswith("lab__")}
    return meta, trk, lab, ((z["frames"], z["fidx"]) if frames else None)


# ---------------------------------------------------------------- Q0 prompt (GPU)
def qprompt(meta, trk):
    import r62_vlm as V
    T, K = meta["T"], V.kf(meta["T"])
    rows = [f"  {k}: {V._pts(trk[k], K)}" for k in sorted(trk)]
    when = ("The edit applies from the start of the clip." if meta["t_e"] == 0 else
            f"The edit takes effect from frame {meta['t_e']}; before it the clip is unchanged.")
    return (
        f"These are 8 frames of a {T}-frame clip (24 fps; frame numbers above each image; images scaled to 960x540, "
        f"coordinates below in the original 1280x720 pixels; y grows downward). Every tracked object is marked by a magenta "
        f"dot with its id.\n\nTracked object centres (x, y) in the SOURCE clip at frames {K}:\n" + "\n".join(rows) +
        f"\n\nEdit instruction: \"{meta['prompt']}\"\n{when}\n\n"
        "Task: do NOT predict coordinates. Say qualitatively how each object's position at the END of the edited clip differs "
        "from its END position in the source clip. Objects the edit does not touch can still change through collisions, "
        "and an object that was hit in the source may not be hit any more. Think about the layout you see (surfaces, edges, "
        "slopes, walls, which object hits which) and the physics of the change.\n\n"
        "First reason briefly (at most 150 words). Then output one JSON object mapping EVERY id to "
        "{\"dir\": one of none, left, right, up, down, up-left, up-right, down-left, down-right, removed; "
        "\"amount\": one of small (under 5% of the image width), medium (5-20%), large (over 20%)}, inside ```json ... ```.")


def qgen():
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    import r62_vlm as V
    shard, nsh = int(sys.argv[2]), int(sys.argv[3])
    proc = AutoProcessor.from_pretrained(V.MODEL)
    frac = 0.88
    if os.environ.get("VLLM_GB"):
        import torch
        frac = min(0.9, float(os.environ["VLLM_GB"]) / (torch.cuda.get_device_properties(0).total_memory / 1e9))
    llm = LLM(V.MODEL, max_model_len=32768, limit_mm_per_prompt={"image": 8, "video": 0}, gpu_memory_utilization=frac, seed=0)
    ids = sorted(p.stem for p in (VI / "inputs" / "V0").glob("*.json"))
    jobs = [(s, i) for s in SEEDS for i in ids[shard::nsh] if not (O / "raw" / f"s{s}" / f"{i}.json").exists()]
    print("jobs", len(jobs), flush=True)
    for b0 in range(0, len(jobs), 64):
        chunk = jobs[b0:b0 + 64]
        reqs, sps = [], []
        for s, i in chunk:
            meta, trk, _, (frames, fidx) = load_in("V0", i, frames=True)
            content = []
            for t in fidx:
                content += [{"type": "text", "text": f"Frame {int(t)}:"}, {"type": "image"}]
            content.append({"type": "text", "text": qprompt(meta, trk)})
            txt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
            reqs.append({"prompt": txt, "multi_modal_data": {"image": [Image.fromarray(im) for im in frames]}})
            sps.append(SamplingParams(temperature=0.7, top_p=0.9, max_tokens=2000, seed=1000 * s + zlib.crc32(i.encode()) % 997))
        for (s, i), o in zip(chunk, llm.generate(reqs, sps)):
            d = O / "raw" / f"s{s}"
            d.mkdir(parents=True, exist_ok=True)
            json.dump({"id": i, "seed": s, "text": o.outputs[0].text, "engine": "vllm"}, open(d / f"{i}.json", "w"))
        print(b0 + len(chunk), "/", len(jobs), flush=True)


def qparse(text, ids):
    m = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(re.sub(r",\s*([\]}])", r"\1", m[-1]))
    except Exception:  # noqa: BLE001
        return None
    out = {}
    for k in ids:
        v = d.get(k)
        if not isinstance(v, dict):
            continue
        dr, am = str(v.get("dir", "")).strip().lower(), str(v.get("amount", "")).strip().lower()
        if dr == "removed":
            out[k] = "removed"
        elif dr in DIRS:
            u = np.array(DIRS[dr], float)
            n = np.linalg.norm(u)
            out[k] = (u / n * AMT.get(am, 150.0)) if n > 0 else np.zeros(2)
    return out


# ---------------------------------------------------------------- engine tracks (CPU)
def eng_item(args):
    i, e = args
    import r61
    import r62_engine as E
    try:
        a = E.a3_inputs(i, e)
        t_e, T, Ps = a["t_e"], a["T"], a["Ps"]
        xy = {b: v["p"][:T, :2] for b, v in Ps.items()}
        sc = E.Scene(xy, a["rw"], t_e, T)
        x, _, _ = E.fit(sc)
        P = sc.params(x)
        rep = sc.sim(P)
        if e["edit_kind"] == "SET":
            ed = sc.sim(E.edit_params(P, a["tg"], a["prop"], a["fac"] or 1.0))
        else:
            ed = sc.sim(P, removed=set(a["tg"]))
        noedit = {b: u[0] for b, u in a["uvs"].items()}

        def proj(pr):
            o = {}
            for b, q in pr.items():
                z = Ps[b]["p"][:T, 2].copy()
                z = np.where(np.isnan(z), np.nanmedian(z) if (~np.isnan(z)).any() else 0.0, z)
                p3 = np.concatenate([q, z[:, None]], 1)
                o[b] = np.where(np.isnan(q[:, :1]), np.nan, r61.project(np.nan_to_num(p3), a["w2c"][:T], a["f"], a["W"], a["H"])[0])
                o[b][:t_e] = noedit[b][:t_e]
            return o
        e3d = proj(r61.dlt({b: xy[b] for b in sc.b}, ed, rep))
        d = {"t_e": np.array(t_e)}
        d.update({f"trk__{b}": v for b, v in noedit.items()})
        d.update({f"lab__{b}": v for b, v in a["lab"].items()})
        d.update({f"pred__{b}": v for b, v in e3d.items()})
        (O / "eng").mkdir(parents=True, exist_ok=True)
        np.savez(O / "eng" / f"{i}.npz", **d)
        return i, "ok"
    except Exception as ex:  # noqa: BLE001
        return i, repr(ex)[:200]


def eng():
    import r60
    items = [(i, e) for i, e in r60.manifest().items() if e["edit_kind"] in ("SET", "DELETE")]
    with Pool(int(os.environ.get("NPROC", "16"))) as pool:
        for i, r in pool.imap_unordered(eng_item, items):
            print(i, r, flush=True)


# ---------------------------------------------------------------- metric (CPU)
def end_delta(S, X):
    """end-position change X - S at the last frame where both are valid; None if never both valid."""
    ok = ~np.isnan(S[:, 0]) & ~np.isnan(X[:, 0])
    if not ok.any():
        return None, None
    t = int(np.nonzero(ok)[0][-1])
    return X[t] - S[t], t


def qual(trk, lab, dP):
    """dP: body -> predicted end delta (2,) or None. Returns hits dict or None if no visible change."""
    dG = {}
    for b in lab:
        if b in trk:
            d, _ = end_delta(trk[b], lab[b])
            if d is not None:
                dG[b] = d
    if not dG:
        return None
    f = max(dG, key=lambda b: np.linalg.norm(dG[b]))
    g = dG[f]
    if np.linalg.norm(g) < MIN_PX:
        return None
    p = dP.get(f)
    p = np.zeros(2) if p is None or (isinstance(p, str)) else p
    ng, npp = np.linalg.norm(g), np.linalg.norm(p)
    cos = float(p @ g / (npp * ng)) if npp > 0 else 0.0
    dh = bool(npp >= max(10.0, 0.25 * ng) and cos >= 0.5)
    mh = bool(dh and 0.4 <= npp / ng <= 2.5)
    nz = {b: np.linalg.norm(v) for b, v in dP.items() if v is not None and not isinstance(v, str)}
    who = bool(nz and max(nz, key=nz.get) == f and max(nz.values()) > 0)
    return {"dir": dh, "mag": mh, "who": who, "focus": f, "dG": [round(float(x), 1) for x in g]}


def track_delta(trk, pred):
    out = {}
    for b in trk:
        if b in pred:
            d, _ = end_delta(trk[b], pred[b])
            out[b] = d
    return out


def h0_delta(meta, trk):
    import r62_vlm as V
    t_e = meta["t_e"]
    out = {}
    if meta["kind"] == "SET":
        fac = V._fac(meta["prompt"])
        up = fac > 1
        sign = {"friction": -1, "mass": -1, "restitution": 1, "initial_velocity": 1}.get(meta["prop"], 0) * (1 if up else -1)
        for b, S in trk.items():
            ok = np.nonzero(~np.isnan(S[:, 0]))[0]
            ok = ok[ok >= t_e]
            if len(ok) < 2:
                continue
            net = S[ok[-1]] - S[ok[0]]
            out[b] = sign * 0.3 * net if np.linalg.norm(net) >= MIN_PX else np.zeros(2)
    else:
        for b, S in trk.items():
            ok = np.nonzero(~np.isnan(S[:, 0]))[0]
            ok = ok[ok >= t_e]
            if len(ok) < 4:
                continue
            early = np.linalg.norm(S[ok[min(3, len(ok) - 1)]] - S[ok[0]])
            net = S[ok[-1]] - S[ok[0]]
            out[b] = (S[ok[0]] - S[ok[-1]]) if (early < 3.0 and np.linalg.norm(net) >= MIN_PX) else np.zeros(2)
    return out


def score():
    import r61
    import r62_vlm as V
    lad = json.load(open(R / "runs/r61/ladder.json"))
    rows = {}
    for p in sorted((VI / "inputs" / "V0").glob("*.json")):
        i = p.stem
        meta, trk, lab, _ = load_in("V0", i)
        r = rows.setdefault(i, {"kind": meta["kind"], "prop": meta["prop"], "scene": meta["scene"],
                                "vertical": bool(lad.get(i, {}).get("vertical"))})
        q = qual(trk, lab, h0_delta(meta, trk))
        if q is None:
            r["no_change_V0"] = True
            continue
        r["H0"] = q
        for arm in ("Q0", "V0", "F0"):
            per = []
            for s in SEEDS:
                f = (O / "raw" / f"s{s}" / f"{i}.json") if arm == "Q0" else (VI / "raw" / arm / f"s{s}" / f"{i}.json")
                if not f.exists():
                    continue
                txt = json.load(open(f))["text"]
                if arm == "Q0":
                    dP = qparse(txt, sorted(trk)) or {}
                else:
                    pts = V.parse(txt, sorted(trk), len(V.kf(meta["T"])))
                    pred = {k: (V.to_track(trk[k], pts[k], meta["t_e"], meta["T"]) if pts and k in pts else trk[k]) for k in trk}
                    dP = track_delta(trk, pred)
                per.append(qual(trk, lab, dP))
            if per:
                r[arm] = {k: round(float(np.mean([x[k] for x in per])), 3) for k in ("dir", "mag", "who")}
        if (VI / "inputs" / "V2" / f"{i}.json").exists():
            m2, t2, l2, _ = load_in("V2", i)
            per = []
            for s in SEEDS:
                f = VI / "raw" / "V2" / f"s{s}" / f"{i}.json"
                if f.exists():
                    pts = V.parse(json.load(open(f))["text"], sorted(t2), len(V.kf(m2["T"])))
                    pred = {k: (V.to_track(t2[k], pts[k], m2["t_e"], m2["T"]) if pts and k in pts else t2[k]) for k in t2}
                    per.append(qual(t2, l2, track_delta(t2, pred)))
            per = [x for x in per if x is not None]
            if per:
                r["V2"] = {k: round(float(np.mean([x[k] for x in per])), 3) for k in ("dir", "mag", "who")}
        fe = O / "eng" / f"{i}.npz"
        if fe.exists():
            z = np.load(fe)
            te = {k[5:]: z[k] for k in z.files if k.startswith("trk__")}
            le = {k[5:]: z[k] for k in z.files if k.startswith("lab__")}
            pe = {k[6:]: z[k] for k in z.files if k.startswith("pred__")}
            q = qual(te, le, track_delta(te, pe))
            if q is not None:
                r["E"] = {k: q[k] for k in ("dir", "mag", "who")}
    json.dump(rows, open(O / "rows.json", "w"), indent=1, default=lambda x: x if not isinstance(x, np.generic) else x.item())
    rng = np.random.default_rng(72)
    res = {"no_change_excluded": {k: sum(1 for r in rows.values() if r["kind"] == k and r.get("no_change_V0")) for k in ("SET", "DELETE")}}
    arms = ("Q0", "H0", "V0", "F0", "V2", "E")
    for kind in ("SET", "DELETE"):
        for sub, sel in (("all", lambda i: True), ("heldout", lambda i: not isdev(i)),
                         ("planar", lambda i: not rows[i]["vertical"]), ("vertical", lambda i: rows[i]["vertical"])):
            ids = [i for i, r in rows.items() if r["kind"] == kind and "H0" in r and sel(i)]
            if not ids:
                continue
            key = f"{kind}_{sub}"
            res[key] = {"n": len(ids)}
            for a in arms:
                v = [rows[i][a] for i in ids if a in rows[i]]
                if v:
                    res[key][a] = {m: round(float(np.mean([float(x[m]) for x in v])), 3) for m in ("dir", "mag", "who")}
                    res[key][a]["n"] = len(v)
            both = [i for i in ids if "Q0" in rows[i]]
            if both:
                res[f"{key}_Q0dir"] = r61.boot([rows[i]["Q0"]["dir"] for i in both], rng)
                res[f"{key}_Q0-H0dir"] = r61.boot([rows[i]["Q0"]["dir"] - float(rows[i]["H0"]["dir"]) for i in both], rng)
    pp = {}
    for i, r in rows.items():
        if r["kind"] == "SET" and "Q0" in r:
            pp.setdefault(r["prop"], []).append((r["Q0"]["dir"], float(r["H0"]["dir"])))
    res["SET_by_prop"] = {k: {"n": len(v), "Q0": round(float(np.mean([x[0] for x in v])), 3), "H0": round(float(np.mean([x[1] for x in v])), 3)}
                          for k, v in sorted(pp.items())}
    for k, v in res.items():
        print(k, v, flush=True)
    json.dump(res, open(O / "s72.json", "w"), indent=1)


if __name__ == "__main__":
    {"qgen": qgen, "eng": eng, "score": score}[sys.argv[1]]()
