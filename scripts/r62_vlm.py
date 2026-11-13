"""Round 62 V: VLM keyframe path (Qwen3-VL-32B-Instruct). The VLM sees 8 source frames with every track's id drawn at its
centre, every track's centre at keyframes 0, 8, ..., 88, 95, the benchmark's quantitative English prompt and the edit
frame; it answers with every track's centre in the edited clip at the same keyframes (null = removed).
  V0  tracker tracks (round 60 inputs), labels = tracker GT-video tracks (A0 space)          non-oracle, the candidate
  V2  projected GT source centres with GT names, labels = projected GT edit centres (A2 space)
Commands:
  prep                       -> runs/r62/vlm/inputs/<arm>/<id>.npz + frames (CPU)
  gen SHARD NSH [seeds]      -> runs/r62/vlm/raw/<arm>/s<seed>/<id>.json   (GPU; resumable)
  score                      -> runs/r62/vlm/scores.json, runs/r62/s62_vlm.json (CPU)"""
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
O = R / "runs/r62/vlm"
MODEL = "/path/to/.huggingface/hub/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb"
ARMS = tuple(os.environ.get("ARMS", "V0,V2,F0").split(","))
INP = {"V0": "V0", "V2": "V2", "F0": "V0"}  # F0 = V0 inputs + 3 worked examples from other scenes (round 63 F)
SEEDS = (0, 1, 2)
NF = 8


def kf(T):
    return sorted(set(list(range(0, T, 8)) + [T - 1]))


# ---------------------------------------------------------------- prep (CPU)
def prep():
    import cv2
    import r60
    import r61
    import tracks as TR
    import eval_pcve_paste as E
    for arm in ARMS:
        (O / "inputs" / arm).mkdir(parents=True, exist_ok=True)
    man = r60.manifest()
    n = 0
    for i, e in man.items():
        if e["edit_kind"] not in ("SET", "DELETE"):
            continue
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        Ps, w2c, f, W, H = r61.gt3d(Path("scenes") / e["scene"] / "cases" / e["source_case_id"])
        Pe, w2e, _, _, _ = r61.gt3d(Path("scenes") / e["scene"] / "cases" / e["case_id"])
        T = min(96, *(len(v["p"]) for v in Ps.values()))
        tgt = r61.oracle_target(e, Ps, Pe, t_e, cam=(w2c, f, W, H))
        tg = [tgt] if isinstance(tgt, str) else list(tgt or [])
        src = E.read(r60.BM / e["source_video"])[:T]
        pr = e["prompts"].get("quantitative") or e["prompts"]["vague"]
        meta = {"id": i, "kind": e["edit_kind"], "prop": e.get("property"), "scene": e["scene"], "t_e": t_e, "T": T,
                "prompt": pr["en"]}
        # V2: projected GT
        uvs = {b: r61.project(v["p"][:T], w2c[:T], f, W, H)[0] for b, v in Ps.items()}
        lab2 = {b: r61.project(v["p"][:T], w2e[:T], f, W, H)[0] for b, v in Pe.items() if b in uvs}
        if e["edit_kind"] == "DELETE":
            for b in tg:
                lab2.pop(b, None)
        # V0: tracker tracks
        case, _ = r61.load_tracks_only(e)
        v0 = None
        if case is not None and case.get("gt"):
            trk = {k: TR.fill(v["uv"])[:T] for k, v in case["inputs"].items()}
            lab0 = {k: v[:T].copy() for k, v in case["gt"].items()}
            if e["edit_kind"] == "DELETE":
                m = r61.match(uvs, trk, t_e)
                inv = {g: k for k, g in m.items()}
                for b in tg:
                    if b in inv and inv[b] in lab0:
                        lab0[inv[b]][t_e:] = np.nan
            v0 = (trk, lab0)
        for arm, pack in (("V2", (uvs, lab2)), ("V0", v0)):
            if pack is None:
                continue
            trk, lab = pack
            trk = {k: v for k, v in trk.items() if (~np.isnan(v[:, 0])).any()}
            idx = np.round(np.linspace(0, T - 1, NF)).astype(int)
            fr = []
            for t in idx:
                im = np.ascontiguousarray(src[t])
                if im.dtype != np.uint8:
                    im = (np.clip(im, 0, 1) * 255).astype(np.uint8) if im.max() <= 1.0 else im.astype(np.uint8)
                im = im.copy()
                for k, v in trk.items():
                    if np.isnan(v[t, 0]):
                        continue
                    x, y = int(v[t, 0] * im.shape[1] / 1280), int(v[t, 1] * im.shape[0] / 720)
                    cv2.circle(im, (x, y), 4, (255, 0, 255), -1)
                    for c, th in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                        cv2.putText(im, k, (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, th, cv2.LINE_AA)
                fr.append(cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA))
            np.savez_compressed(O / "inputs" / arm / f"{i}.npz", frames=np.stack(fr), fidx=idx,
                                **{f"trk__{k}": v.astype(np.float32) for k, v in trk.items()},
                                **{f"lab__{k}": v.astype(np.float32) for k, v in lab.items()})
            json.dump(dict(meta, arm=arm, tracks=sorted(trk), labels=sorted(lab)), open(O / "inputs" / arm / f"{i}.json", "w"))
        n += 1
    print("prepared", n, flush=True)


def load_in(arm, i):
    z = np.load(O / "inputs" / INP[arm] / f"{i}.npz")
    meta = json.load(open(O / "inputs" / INP[arm] / f"{i}.json"))
    trk = {k[5:]: z[k].astype(np.float64) for k in z.files if k.startswith("trk__")}
    lab = {k[5:]: z[k].astype(np.float64) for k in z.files if k.startswith("lab__")}
    return meta, z["frames"], z["fidx"], trk, lab


def prompt_text(meta, trk):
    T, K = meta["T"], kf(meta["T"])
    rows = []
    for k in sorted(trk):
        pts = ["null" if np.isnan(trk[k][t, 0]) else f"[{int(round(trk[k][t, 0]))},{int(round(trk[k][t, 1]))}]" for t in K]
        rows.append(f"  {k}: [{', '.join(pts)}]")
    kind = ("If the instruction removes an object, give null for that object from the first listed frame at or after "
            "the edit frame onwards; the other objects then move as they would without it.\n") if meta["kind"] == "DELETE" else ""
    return (
        f"These are {NF} frames of a {T}-frame clip (24 fps; frame numbers shown above each image; images are scaled to "
        f"960x540, coordinates below are in the original 1280x720 pixels). Every tracked object is marked by a magenta dot "
        f"with its id.\n\nTracked object centres (x, y) at frames {K}:\n" + "\n".join(rows) +
        f"\n\nEdit instruction: \"{meta['prompt']}\"\n" +
        ("The edit applies from the very start of the clip (frame 0 here, counting from 0), so only the starting "
         "positions are fixed.\n\nTask:" if meta["t_e"] == 0 else
         f"The edit takes effect from frame {meta['t_e']} (counting from 0). Frames before it stay exactly as in the "
         f"source.\n\nTask:") + f" predict the centre of EVERY tracked object in the EDITED clip at the same "
        f"frames {K}. Use the same ids. Objects the edit does not touch directly can still change their motion through "
        f"collisions with the edited object. {kind}Use what you see in the frames (layout, contacts, directions) and "
        f"the physics of the change (mass, friction, restitution, speed).\n\nFirst reason briefly (at most 150 words) "
        f"about how the edit changes the motion. Then output one JSON object mapping each id to a list of {len(K)} "
        f"[x, y] pairs (or null), inside ```json ... ```.")


def _fac(prompt):
    m = re.search(r"([0-9]*\.?[0-9]+)\s*times", prompt)
    return float(m.group(1)) if m else 1.0


def _pts(tr, K):
    return "[" + ", ".join("null" if np.isnan(tr[t, 0]) else f"[{int(round(tr[t, 0]))},{int(round(tr[t, 1]))}]" for t in K) + "]"


_TCACHE = {}


def _tracks_v0(j):
    """meta, tracks, labels of a V0 input without decompressing its frames (cached)."""
    if j not in _TCACHE:
        z = np.load(O / "inputs" / "V0" / f"{j}.npz")
        _TCACHE[j] = (json.load(open(O / "inputs" / "V0" / f"{j}.json")),
                      {k[5:]: z[k].astype(np.float64) for k in z.files if k.startswith("trk__")},
                      {k[5:]: z[k].astype(np.float64) for k in z.files if k.startswith("lab__")})
    return _TCACHE[j]


_MCACHE = []


def examples_text(i, meta, k=3):
    """Round 63 F: 3 worked examples from OTHER scenes (leave-one-scene-out): same edit kind, same property first, nearest
    factor (log). Each gives the instruction, the source centres and the ground-truth edited centres (tracker tracks of the
    benchmark's edited video), text only. This calibrates the VLM to how the benchmark's simulator behaves."""
    cand = []
    if not _MCACHE:
        _MCACHE.extend(json.load(open(p)) for p in sorted((O / "inputs" / "V0").glob("*.json")))
    for m in _MCACHE:
        if m["scene"] == meta["scene"] or m["kind"] != meta["kind"]:
            continue
        same = m["prop"] == meta["prop"]
        d = abs(np.log(max(_fac(m["prompt"]), 1e-3)) - np.log(max(_fac(meta["prompt"]), 1e-3)))
        cand.append((0 if same else 1, round(float(d), 3), zlib.crc32(m["id"].encode()), m["id"]))
    out = []
    for n, (_, _, _, j) in enumerate(sorted(cand)[:k]):
        m, trk, lab = _tracks_v0(j)
        K = kf(m["T"])
        src = "\n".join(f"    {b}: {_pts(trk[b], K)}" for b in sorted(trk))
        edt = "\n".join(f"    {b}: {_pts(lab[b], K)}" for b in sorted(lab))
        out.append(f"Example {n + 1} (a different scene, {m['scene'].replace('_', ' ')}). Instruction: \"{m['prompt']}\" "
                   f"(edit from frame {m['t_e']}). Source centres at frames {K}:\n{src}\nTrue centres in the EDITED clip:\n{edt}")
    return ("Worked examples from the same simulator (other scenes), to show how such edits change the motion here:\n\n"
            + "\n\n".join(out) + "\n\nNow the clip above.\n\n")


# ---------------------------------------------------------------- gen (GPU)
def gen():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    shard, nsh = int(sys.argv[2]), int(sys.argv[3])
    seeds = [int(s) for s in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(SEEDS)
    bs = int(os.environ.get("BS", "4"))
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    jobs = []
    for arm in ARMS:
        ids = sorted(p.stem for p in (O / "inputs" / INP[arm]).glob("*.json"))
        for s in seeds:
            for i in ids[shard::nsh]:
                if not (O / "raw" / arm / f"s{s}" / f"{i}.json").exists():
                    jobs.append((arm, s, i))
    print("jobs", len(jobs), flush=True)
    for b0 in range(0, len(jobs), bs):
        chunk = jobs[b0:b0 + bs]
        convs = []
        for arm, s, i in chunk:
            meta, frames, fidx, trk, _ = load_in(arm, i)
            content = []
            for t, im in zip(fidx, frames):
                content += [{"type": "text", "text": f"Frame {int(t)}:"}, {"type": "image", "image": Image.fromarray(im)}]
            content.append({"type": "text", "text": prompt_text(meta, trk)})
            convs.append([{"role": "user", "content": content}])
        inp = proc.apply_chat_template(convs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt", padding=True).to(model.device)
        torch.manual_seed(1000 * chunk[0][1] + b0)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=1400, do_sample=True, temperature=0.7, top_p=0.9)
        txt = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for (arm, s, i), t in zip(chunk, txt):
            d = O / "raw" / arm / f"s{s}"
            d.mkdir(parents=True, exist_ok=True)
            json.dump({"id": i, "arm": arm, "seed": s, "text": t}, open(d / f"{i}.json", "w"))
        print(b0 + len(chunk), "/", len(jobs), flush=True)


def genv():
    """Same prompts and sampling as gen, served by vLLM (one engine per GPU shard; ~10x faster than HF decode)."""
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    shard, nsh = int(sys.argv[2]), int(sys.argv[3])
    seeds = [int(s) for s in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(SEEDS)
    proc = AutoProcessor.from_pretrained(MODEL)
    frac = 0.88
    if os.environ.get("VLLM_GB"):  # pool guest: cap at a fixed number of GB on whatever GPU it lands on
        import torch
        frac = min(0.9, float(os.environ["VLLM_GB"]) / (torch.cuda.get_device_properties(0).total_memory / 1e9))
    llm = LLM(MODEL, max_model_len=32768, limit_mm_per_prompt={"image": NF}, gpu_memory_utilization=frac, seed=0)
    jobs = []
    for arm in ARMS:
        ids = sorted(p.stem for p in (O / "inputs" / INP[arm]).glob("*.json"))
        for s in seeds:
            for i in ids[shard::nsh]:
                if not (O / "raw" / arm / f"s{s}" / f"{i}.json").exists():
                    jobs.append((arm, s, i))
    print("jobs", len(jobs), flush=True)
    for b0 in range(0, len(jobs), 64):
        chunk = jobs[b0:b0 + 64]
        reqs, sps = [], []
        for arm, s, i in chunk:
            meta, frames, fidx, trk, _ = load_in(arm, i)
            content = []
            for t in fidx:
                content += [{"type": "text", "text": f"Frame {int(t)}:"}, {"type": "image"}]
            content.append({"type": "text", "text": (examples_text(i, meta) if arm == "F0" else "") + prompt_text(meta, trk)})
            txt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
            reqs.append({"prompt": txt, "multi_modal_data": {"image": [Image.fromarray(im) for im in frames]}})
            sps.append(SamplingParams(temperature=0.7, top_p=0.9, max_tokens=1400, seed=1000 * s + zlib.crc32(i.encode()) % 997))
        outs = llm.generate(reqs, sps)
        for (arm, s, i), o in zip(chunk, outs):
            d = O / "raw" / arm / f"s{s}"
            d.mkdir(parents=True, exist_ok=True)
            json.dump({"id": i, "arm": arm, "seed": s, "text": o.outputs[0].text, "engine": "vllm"}, open(d / f"{i}.json", "w"))
        print(b0 + len(chunk), "/", len(jobs), flush=True)


# ---------------------------------------------------------------- score (CPU)
def parse(text, ids, nk):
    m = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)
    blob = m[-1] if m else (re.findall(r"(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", text, re.S) or [None])[-1]
    if blob is None:
        return None
    try:
        d = json.loads(blob)
    except Exception:  # noqa: BLE001
        try:
            d = json.loads(re.sub(r",\s*([\]}])", r"\1", blob))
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
            elif isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(c, (int, float)) for c in p):
                pts.append((float(p[0]), float(p[1])))
            else:
                pts = None
                break
        if pts is not None:
            out[k] = pts
    return out


def to_track(src, pts, t_e, T):
    """Source before t_e; anchor (t_e, source[t_e]); keyframes after t_e; linear in between; null -> nan onwards."""
    K = kf(T)
    tr = src.copy()
    xs, ys, xx = [t_e], [src[t_e, 0]], [src[t_e, 1]]
    gone = None
    for t, p in zip(K, pts):
        if t <= t_e:
            continue
        if p is None:
            gone = t if gone is None else gone
            continue
        if gone is None:
            xs.append(t)
            ys.append(p[0])
            xx.append(p[1])
    if np.isnan(ys[0]):
        return tr
    tt = np.arange(t_e, T)
    tr[t_e:, 0] = np.interp(tt, xs, ys)
    tr[t_e:, 1] = np.interp(tt, xs, xx)
    if gone is not None:
        tr[gone:] = np.nan
    return tr


def score():
    import r61
    res, rows = {}, {}
    for arm in ARMS:
        for p in sorted((O / "inputs" / INP[arm]).glob("*.json")):
            i = p.stem
            meta, _, _, trk, lab = load_in(arm, i)
            T, t_e = meta["T"], meta["t_e"]
            r = rows.setdefault(i, {"kind": meta["kind"], "prop": meta["prop"], "scene": meta["scene"]})
            per = []
            for s in SEEDS:
                f = O / "raw" / arm / f"s{s}" / f"{i}.json"
                if not f.exists():
                    continue
                pts = parse(json.load(open(f))["text"], sorted(trk), len(kf(T)))
                pred = {k: (to_track(trk[k], pts[k], t_e, T) if pts and k in pts else trk[k]) for k in trk}
                per.append((r61.tpes(pred, trk, lab, t_e, T), 0 if pts is None else len(pts), len(trk)))
            if per and all(x[0] is not None for x in per):
                r[arm] = round(float(np.mean([x[0] for x in per])), 3)
                r[f"{arm}_seeds"] = [x[0] for x in per]
                r[f"{arm}_parsed"] = [f"{x[1]}/{x[2]}" for x in per]
    json.dump(rows, open(O / "scores.json", "w"), indent=1)
    lad = json.load(open(R / "runs/r61/ladder.json"))
    nul = json.load(open(R / "runs/r61/nulls.json"))
    rng = np.random.default_rng(62)
    dev = [("ball_box_rebound", "soft_push"), ("dining", "heavy_cup"), ("air_hockey", "grippy"), ("air_hockey", "soft_push"),
           ("bowling", "light_ball"), ("table_marble", "soft_push"), ("toy_car", "soft_push"), ("dining", "soft_push")]
    isdev = lambda i: any(s in i.split("__")[0] and c in i for s, c in dev)  # noqa: E731
    for kind in ("SET", "DELETE"):
        for sub, sel in (("all", lambda i: True), ("heldout", lambda i: not isdev(i)),
                         ("planar", lambda i: not lad.get(i, {}).get("vertical")), ("vertical", lambda i: bool(lad.get(i, {}).get("vertical")))):
            ids = [i for i, r in rows.items() if r["kind"] == kind and sel(i) and r.get("V0") is not None and r.get("V2") is not None]
            if not ids:
                continue
            key = f"{kind}_{sub}"
            res[key] = {"n": len(ids), "V0": round(float(np.mean([rows[i]["V0"] for i in ids])), 3),
                        "V2": round(float(np.mean([rows[i]["V2"] for i in ids])), 3)}
            for a in ("A0", "A0d", "A2", "A2d", "A3d"):
                v = [lad[i][a] for i in ids if lad.get(i, {}).get(a) is not None]
                if len(v) == len(ids):
                    res[key][a] = round(float(np.mean(v)), 3)
            if kind == "SET":
                for a in ("freeze", "slow"):
                    res[key][a] = round(float(np.mean([nul[i][a] for i in ids if nul.get(i, {}).get(a) is not None])), 3)
            fi = [i for i in ids if rows[i].get("F0") is not None]
            if fi:
                res[key]["F0"] = round(float(np.mean([rows[i]["F0"] for i in fi])), 3)
                res[key]["n_F0"] = len(fi)
                res[f"{key}_F0"] = r61.boot([rows[i]["F0"] for i in fi], rng)
                res[f"{key}_F0-V0"] = r61.boot([rows[i]["F0"] - rows[i]["V0"] for i in fi], rng)
            res[f"{key}_V0"] = r61.boot([rows[i]["V0"] for i in ids], rng)
            res[f"{key}_V2-V0"] = r61.boot([rows[i]["V2"] - rows[i]["V0"] for i in ids], rng)
            if kind == "SET" and all(lad.get(i, {}).get("A0d") is not None for i in ids):
                res[f"{key}_V0-A0d"] = r61.boot([rows[i]["V0"] - lad[i]["A0d"] for i in ids], rng)
                res[f"{key}_V2-A2d"] = r61.boot([rows[i]["V2"] - lad[i]["A2d"] for i in ids], rng)
            for a in [x for x in ("V0", "V2", "F0") if all(rows[i].get(f"{x}_seeds") for i in ids)]:
                res[f"{key}_{a}_per_seed"] = [round(float(np.mean([rows[i][f"{a}_seeds"][s] for i in ids if len(rows[i][f"{a}_seeds"]) > s])), 3)
                                              for s in range(len(SEEDS))]
    pp = {}
    for i, r in rows.items():
        if r["kind"] == "SET" and r.get("V0") is not None and r.get("V2") is not None:
            pp.setdefault(r["prop"], []).append((r["V0"], r["V2"]))
    res["SET_by_prop"] = {k: {"n": len(v), "V0": round(float(np.mean([x[0] for x in v])), 3), "V2": round(float(np.mean([x[1] for x in v])), 3)}
                          for k, v in sorted(pp.items())}
    pf = [x for r in rows.values() for a in ARMS for x in r.get(f"{a}_parsed", [])]
    res["parse"] = {"outputs": len(pf), "full": sum(1 for x in pf if x.split("/")[0] == x.split("/")[1]),
                    "none": sum(1 for x in pf if x.startswith("0/"))}
    for k, v in res.items():
        print(k, v, flush=True)
    json.dump(res, open(R / "runs/r62/s62_vlm.json", "w"), indent=1)


if __name__ == "__main__":
    {"prep": prep, "gen": gen, "genv": genv, "score": score}[sys.argv[1]]()
