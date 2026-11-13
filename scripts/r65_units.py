"""Round 65 U: the VLM gets the physical units it cannot see in pixels.
Same model, frames (V2 inputs: GT body names drawn), items, keyframes and 3 seeds as round 62 V2. In place of pixel tracks
it gets every body's GT world centre (x, y, z in metres, z up, gravity -9.81 m/s^2) at the keyframes, the frame rate,
the benchmark's own physical parameters of the source (scenario.physics + objects: masses kg, radii m, speeds m/s,
friction / restitution, table footprint ...) and the edit's parameter change (physics_diff from -> to). It answers with
every body's world centre in the edited clip at the keyframes (null = removed), which is projected with the GT camera
and scored in V2's label space (projected GT edit centres). U2 - V2 = the value of the units.
  build              -> runs/r65/inputs/<id>.json (prompt text + meta)        (CPU)
  gen SHARD NSH      -> runs/r65/raw/s<seed>/<id>.json                         (vLLM, GPU)
  score              -> runs/r65/scores.json, runs/r65/s65.json                (CPU)"""
import json
import os
import re
import sys
import zlib
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r65"
SEEDS = (0, 1, 2)
MODEL = "/path/to/.huggingface/hub/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb"
SKIP = ("render", "lighting", "seed", "camera", "balls", "materials", "textures", "environment", "hdri", "colors", "colour", "color")


def kf(T):
    return sorted(set(list(range(0, T, 8)) + [T - 1]))


def _clean(x, depth=0):
    if isinstance(x, dict):
        return {k: _clean(v, depth + 1) for k, v in x.items() if not any(s in k.lower() for s in SKIP)}
    if isinstance(x, list):
        return [_clean(v, depth + 1) for v in x[:12]]
    if isinstance(x, float):
        return round(x, 4)
    return x


def build():
    import r60
    import r61
    (O / "inputs").mkdir(parents=True, exist_ok=True)
    n = 0
    for i, e in r60.manifest().items():
        if e["edit_kind"] not in ("SET", "DELETE"):
            continue
        if not (R / "runs/r62/vlm/inputs/V2" / f"{i}.json").exists():
            continue
        d = json.load(open(r60.BM / "scenes" / e["scene"] / "cases" / e["source_case_id"] / "ground_truth_transforms.json"))
        Ps, w2c, f, W, H = r61.gt3d(Path("scenes") / e["scene"] / "cases" / e["source_case_id"])
        T = min(96, *(len(v["p"]) for v in Ps.values()))
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        K = kf(T)
        rows = []
        for b in sorted(Ps):
            p = Ps[b]["p"]
            pts = ["null" if np.isnan(p[t, 0]) else f"[{p[t, 0]:.3f},{p[t, 1]:.3f},{p[t, 2]:.3f}]" for t in K]
            rows.append(f"  {b}: [{', '.join(pts)}]")
        phys = _clean({"scenario": d.get("scenario", {}), "objects": d.get("objects", {}),
                       **{k: d[k] for k in ("table", "table_top_z", "room", "world_offset", "sim_to_world") if k in d}})
        pj = json.dumps(phys, separators=(",", ":"))[:3500]
        diff = {k: v for k, v in (e.get("physics_diff") or {}).items() if k != "timing"}
        pr = (e["prompts"].get("quantitative") or e["prompts"]["vague"])["en"]
        start = ("The edit applies from the very start of the clip (frame 0), so only the starting positions are fixed."
                 if t_e == 0 else f"The edit takes effect from frame {t_e} (counting from 0); frames before it stay as in the source.")
        dele = ("If the instruction removes an object, give null for it from the first listed frame at or after the edit "
                "frame onwards; the other objects then move as they would without it.\n") if e["edit_kind"] == "DELETE" else ""
        text = (
            "These are 8 frames of the source clip; every simulated body is marked by a magenta dot with its id.\n\n"
            "PHYSICAL UNITS (the clip is a rigid-body simulation rendered at 24 fps, i.e. 1/24 s per frame; world "
            "coordinates in metres, z points up, gravity -9.81 m/s^2 along z).\n"
            f"Simulation parameters of the SOURCE clip (masses in kg, lengths in m, speeds in m/s; parameter positions may "
            f"be in the simulator's own frame, use the world positions below for where things are):\n{pj}\n\n"
            f"Body centres in world metres [x, y, z] at frames {K} in the SOURCE clip:\n" + "\n".join(rows) +
            f"\n\nEdit instruction: \"{pr}\"\nExact parameter change: {json.dumps(diff)}\n{start}\n\n"
            f"Task: predict the world centre [x, y, z] in metres of EVERY body listed above in the EDITED clip at the "
            f"same frames {K}. Use the same ids. Bodies the edit does not touch can still change their motion through "
            f"collisions. {dele}Work it out quantitatively from the units: speeds from the source positions, momentum "
            f"and restitution in collisions, deceleration from friction (mu * g), gravity for anything that falls, and "
            f"where the source shows bodies stopping, bouncing or leaving a surface.\n\nReason step by step with numbers "
            f"(at most 400 words). Then output one JSON object mapping each id to a list of {len(K)} [x, y, z] triples "
            f"(or null), inside ```json ... ```.")
        json.dump({"id": i, "kind": e["edit_kind"], "prop": e.get("property"), "scene": e["scene"], "t_e": t_e, "T": T,
                   "bodies": sorted(Ps), "text": text}, open(O / "inputs" / f"{i}.json", "w"))
        n += 1
    print("built", n, flush=True)


def gen():
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    import r62_vlm as V
    shard, nsh = int(sys.argv[2]), int(sys.argv[3])
    proc = AutoProcessor.from_pretrained(MODEL)
    frac = 0.88
    if os.environ.get("VLLM_GB"):
        import torch
        frac = min(0.9, float(os.environ["VLLM_GB"]) / (torch.cuda.get_device_properties(0).total_memory / 1e9))
    llm = LLM(MODEL, max_model_len=32768, limit_mm_per_prompt={"image": V.NF, "video": 0}, gpu_memory_utilization=frac, seed=0)
    ids = sorted(p.stem for p in (O / "inputs").glob("*.json"))[shard::nsh]
    def done(s, i):  # a finished output has a closed ```json block; truncated ones (hit max_tokens) are regenerated
        f = O / "raw" / f"s{s}" / f"{i}.json"
        return f.exists() and re.search(r"```json\s*\{.*?\}\s*```", json.load(open(f))["text"], re.S) is not None
    jobs = [(s, i) for s in SEEDS for i in ids if not done(s, i)]
    print("jobs", len(jobs), flush=True)
    for b0 in range(0, len(jobs), 64):
        chunk = jobs[b0:b0 + 64]
        reqs, sps = [], []
        for s, i in chunk:
            m = json.load(open(O / "inputs" / f"{i}.json"))
            _, frames, fidx, _, _ = V.load_in("V2", i)
            content = []
            for t in fidx:
                content += [{"type": "text", "text": f"Frame {int(t)}:"}, {"type": "image"}]
            content.append({"type": "text", "text": m["text"]})
            txt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
            reqs.append({"prompt": txt, "multi_modal_data": {"image": [Image.fromarray(im) for im in frames]}})
            sps.append(SamplingParams(temperature=0.7, top_p=0.9, max_tokens=8192, seed=1000 * s + zlib.crc32(i.encode()) % 997))
        outs = llm.generate(reqs, sps)
        for (s, i), o in zip(chunk, outs):
            d = O / "raw" / f"s{s}"
            d.mkdir(parents=True, exist_ok=True)
            json.dump({"id": i, "seed": s, "text": o.outputs[0].text, "engine": "vllm"}, open(d / f"{i}.json", "w"))
        print(b0 + len(chunk), "/", len(jobs), flush=True)


def parse3(text, ids, nk):
    m = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m[-1])
    except Exception:  # noqa: BLE001
        try:
            d = json.loads(re.sub(r",\s*([\]}])", r"\1", m[-1]))
        except Exception:  # noqa: BLE001
            return None
    out = {}
    for k in ids:
        v = d.get(k)
        if not isinstance(v, list) or len(v) != nk:
            continue
        pts = []
        for p in v:
            if p is None:
                pts.append(None)
            elif isinstance(p, (list, tuple)) and len(p) == 3 and all(isinstance(c, (int, float)) for c in p):
                pts.append(tuple(float(c) for c in p))
            else:
                pts = None
                break
        if pts is not None:
            out[k] = pts
    return out


def to_world(src, pts, t_e, T):
    """source (T,3) before t_e; anchor at t_e; keyframes after; linear; null -> nan onwards."""
    K = kf(T)
    tr = src.copy()
    if np.isnan(src[t_e, 0]):
        return tr
    xs, ps, gone = [t_e], [src[t_e]], None
    for t, p in zip(K, pts):
        if t <= t_e:
            continue
        if p is None:
            gone = t if gone is None else gone
            continue
        if gone is None:
            xs.append(t)
            ps.append(np.array(p))
    ps = np.stack(ps)
    tt = np.arange(t_e, T)
    for c in range(3):
        tr[t_e:, c] = np.interp(tt, xs, ps[:, c])
    if gone is not None:
        tr[gone:] = np.nan
    return tr


def score():
    import r60
    import r61
    man = r60.manifest()
    lad = json.load(open(R / "runs/r61/ladder.json"))
    v62 = json.load(open(R / "runs/r62/vlm/scores.json"))
    rows = {}
    for p in sorted((O / "inputs").glob("*.json")):
        m = json.load(open(p))
        i, e = m["id"], man[m["id"]]
        T, t_e = m["T"], m["t_e"]
        Ps, w2c, f, W, H = r61.gt3d(Path("scenes") / e["scene"] / "cases" / e["source_case_id"])
        Pe, w2e, _, _, _ = r61.gt3d(Path("scenes") / e["scene"] / "cases" / e["case_id"])
        tgt = r61.oracle_target(e, Ps, Pe, t_e, cam=(w2c, f, W, H))
        noedit = {b: r61.project(v["p"][:T], w2c[:T], f, W, H)[0] for b, v in Ps.items()}
        lab = {b: r61.project(v["p"][:T], w2e[:T], f, W, H)[0] for b, v in Pe.items() if b in noedit}
        if e["edit_kind"] == "DELETE":
            for b in ([tgt] if isinstance(tgt, str) else list(tgt or [])):
                lab.pop(b, None)
        per, parsed = [], []
        for s in SEEDS:
            fr = O / "raw" / f"s{s}" / f"{i}.json"
            if not fr.exists():
                continue
            pts = parse3(json.load(open(fr))["text"], m["bodies"], len(kf(T)))
            pred = {}
            for b, v in Ps.items():
                src = v["p"][:T]
                wt = to_world(src, pts[b], t_e, T) if pts and b in pts else src
                uv = r61.project(np.nan_to_num(wt), w2c[:T], f, W, H)[0]
                pred[b] = np.where(np.isnan(wt[:, :1]), np.nan, uv)
                pred[b][:t_e] = noedit[b][:t_e]
            per.append(r61.tpes(pred, noedit, lab, t_e, T))
            parsed.append(0 if not pts else len(pts))
        r = {"kind": m["kind"], "prop": m["prop"], "scene": m["scene"], "U2_seeds": per, "parsed": parsed, "n_bodies": len(m["bodies"])}
        if per and all(x is not None for x in per):
            r["U2"] = round(float(np.mean(per)), 3)
        r["V2"] = v62.get(i, {}).get("V2")
        r["A2d"] = lad.get(i, {}).get("A2d")
        r["A3d"] = lad.get(i, {}).get("A3d")
        rows[i] = r
    json.dump(rows, open(O / "scores.json", "w"), indent=1)
    rng = np.random.default_rng(65)
    dev = [("ball_box_rebound", "soft_push"), ("dining", "heavy_cup"), ("air_hockey", "grippy"), ("air_hockey", "soft_push"),
           ("bowling", "light_ball"), ("table_marble", "soft_push"), ("toy_car", "soft_push"), ("dining", "soft_push")]
    isdev = lambda i: any(s in i.split("__")[0] and c in i for s, c in dev)  # noqa: E731
    res = {}
    for kind in ("SET", "DELETE"):
        for sub, sel in (("all", lambda i: True), ("heldout", lambda i: not isdev(i)),
                         ("planar", lambda i: not lad.get(i, {}).get("vertical")), ("vertical", lambda i: bool(lad.get(i, {}).get("vertical")))):
            ids = [i for i, r in rows.items() if r["kind"] == kind and sel(i) and r.get("U2") is not None and r.get("V2") is not None]
            if not ids:
                continue
            key = f"{kind}_{sub}"
            res[key] = {"n": len(ids), "U2": round(float(np.mean([rows[i]["U2"] for i in ids])), 3),
                        "V2": round(float(np.mean([rows[i]["V2"] for i in ids])), 3)}
            if kind == "SET":
                res[key]["A3d"] = round(float(np.mean([rows[i]["A3d"] for i in ids if rows[i]["A3d"] is not None])), 3)
            res[f"{key}_U2"] = r61.boot([rows[i]["U2"] for i in ids], rng)
            res[f"{key}_U2-V2"] = r61.boot([rows[i]["U2"] - rows[i]["V2"] for i in ids], rng)
            res[f"{key}_U2_per_seed"] = [round(float(np.mean([rows[i]["U2_seeds"][s] for i in ids if len(rows[i]["U2_seeds"]) > s])), 3)
                                         for s in range(len(SEEDS))]
    pp = {}
    for i, r in rows.items():
        if r["kind"] == "SET" and r.get("U2") is not None:
            pp.setdefault(r["prop"], []).append(r["U2"])
    res["SET_by_prop"] = {k: {"n": len(v), "U2": round(float(np.mean(v)), 3)} for k, v in sorted(pp.items())}
    pf = [(x, r["n_bodies"]) for r in rows.values() for x in r["parsed"]]
    res["parse"] = {"outputs": len(pf), "full": sum(1 for x, n in pf if x == n), "none": sum(1 for x, n in pf if x == 0)}
    for k, v in res.items():
        print(k, v, flush=True)
    json.dump(res, open(O / "s65.json", "w"), indent=1)


if __name__ == "__main__":
    {"build": build, "gen": gen, "score": score}[sys.argv[1]]()
