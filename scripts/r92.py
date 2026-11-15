"""Round 92 (pre-registered in RESEARCH.md): the VLM chooses among candidate paths instead of writing them.
Candidates per delete: the 2D predictor (base, BOUND, MOM2-fix + BOUND), the VLM plans of rounds 91 / 91b / 91c (their
saved pred npz), "unchanged" (source tracks) and "all still"; near-duplicates (all bodies within 12 px at every frame)
merged. Each candidate is drawn as trails on the edited frame (one image per option).
  cands (cosmos25)   -> runs/r92/<id>/{opt_<k>.jpg, cands.npz, cands.json (track-PES per option, for scoring only)}
  ask   (vllm_q3vl, Claude API, 5 calls) -> runs/r92/<id>/choice.json
  score (CPU)        -> chosen option's track-PES per half vs predictor and the oracle over the options"""
import importlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r92"
COL = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (255, 128, 0), (0, 255, 0), (255, 0, 0), (0, 128, 255), (255, 255, 255)]


def predictor(case, flags):
    for k in ("PHYS_FRAME", "PHYS_MOMENTUM", "PHYS_DIRCHECK", "PHYS_ACC", "PHYS_ACC2"):
        os.environ.pop(k, None)
    os.environ.update(flags)
    import track_physics2d as PH
    importlib.reload(PH)
    return PH.predict(case["inputs"], case["t_e"], case["T"])


def cands():
    import av
    from PIL import Image, ImageDraw, ImageFont
    import r91
    import tracks as TR
    font = ImageFont.load_default(size=40)
    for i, (e, case, tgt) in r91.cases().items():
        if not case.get("gt"):
            continue
        d = O / i
        d.mkdir(parents=True, exist_ok=True)
        T, t_e = case["T"], case["t_e"]
        names = [n for n in case["inputs"] if n not in (TR.INS, tgt)]
        src = {n: TR.fill(case["inputs"][n]["uv"]).astype(np.float64) for n in names}
        opts = {"unchanged": src, "all still": {n: np.where(np.arange(T)[:, None] >= t_e, src[n][t_e], src[n]) for n in names}}
        for nm, fl in (("pred-base", {}), ("pred-bound", {"PHYS_FRAME": "1280x720"}),
                       ("pred-mom2", {"PHYS_FRAME": "1280x720", "PHYS_MOMENTUM": "2"})):
            p = predictor(case, fl)
            opts[nm] = {n: p[n] for n in names if n in p}
        for run in ("r91", "r91b", "r91c"):
            f = R / "runs" / run / "pred" / f"{i}.npz"
            if f.exists():
                z = np.load(f)
                opts["vlm-" + run] = {n: z[n] for n in names if n in z.files}
        keep = []
        for nm, p in opts.items():
            if any(all(np.nanmax(np.linalg.norm(np.nan_to_num(p[n] - q[n]), axis=1)) < 12 for n in names if n in p and n in q)
                   for _, q in keep):
                continue
            keep.append((nm, p))
        # scoring only (never shown to the VLM)
        noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
        t0 = TR.track_error(noedit, case)
        info = []
        cond = R / "runs/r84/inputs_QZ" / i / "none.mp4"
        with av.open(str(cond if cond.exists() else R / "data/benchmarks/PCVE-RigidBench-full" / e["source_video"])) as c:
            fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        base = Image.fromarray(fr[min(t_e + 1, len(fr) - 1)]).convert("RGB").resize((1280, 720))  # paths are in 1280x720
        allnames = [n for n in case["inputs"] if n != TR.INS]  # the keyframe colour / letter order
        lab = json.load(open(R / "runs/r91/vlm" / i / "bodies.json"))["labels"]
        for k, (nm, p) in enumerate(keep, 1):
            pred = dict(p)
            pred[tgt] = np.full((T, 2), np.nan)
            tp = TR.track_error(pred, case)
            info.append({"option": k, "source": nm, "tpes": max(-1.0, 1 - tp / max(t0, 1e-9)) if t0 == t0 and tp == tp else None})
            im = base.copy()
            dr = ImageDraw.Draw(im)
            for n in names:
                col = COL[allnames.index(n) % len(COL)]
                pts = [tuple(map(float, p[n][t])) for t in range(t_e, T, 2) if not np.isnan(p[n][t, 0])]
                if len(pts) > 1:
                    dr.line(pts, fill=col, width=6)
                if pts:
                    x, y = pts[0]
                    dr.ellipse([x - 10, y - 10, x + 10, y + 10], outline=col, width=4)
                    x, y = pts[-1]
                    dr.ellipse([x - 16, y - 16, x + 16, y + 16], fill=col)
                    dr.rectangle([x + 18, y - 24, x + 60, y + 24], fill=(0, 0, 0))
                    dr.text((x + 22, y - 22), lab.get(n, "?"), fill=col, font=font)
            dr.rectangle([0, 0, 300, 56], fill=(0, 0, 0))
            dr.text((10, 6), f"Option {k}", fill=(255, 255, 255), font=font)
            im.resize((960, 540)).save(d / f"opt_{k}.jpg", quality=88)
        json.dump(info, open(d / "cands.json", "w"), indent=1)
        print(i, [(x["option"], x["source"], None if x["tpes"] is None else round(x["tpes"], 2)) for x in info], flush=True)


PROMPT = """You are judging the physical consequence of an edit to a simulated video.
Image 1: six frames of the ORIGINAL video in time order; every tracked object is circled and labelled, and the object
labelled X is removed by the edit ("{instr}"; X is gone from frame {te} on).
Then {k} candidate predictions of the EDITED video. Each shows one frame of the edited video (X already gone) with the
predicted path of every remaining object drawn as a coloured trail: a small open circle where the object is at frame
{te}, a line along its path, and a filled dot where it ends. An object with no trail stays where it is.
Which option shows what physically happens once X is gone? Reason from the contacts in the original video: an object
X never touched keeps its original motion; an object set moving only because X hit it stays still; an object that X
stopped or deflected keeps going. Answer with the option number only, as the last line, e.g. "3"."""


def ask():
    import base64
    import anthropic
    client = anthropic.Anthropic(api_key=Path(os.path.expanduser("~/.anthropic_api_key")).read_text().strip(), max_retries=5)

    def img(p):
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(p.read_bytes()).decode()}}
    for d in sorted(O.iterdir()):
        if not d.is_dir() or (d / "choice.json").exists() or not (d / "cands.json").exists():
            continue
        info = json.load(open(d / "cands.json"))
        b = json.load(open(R / "runs/r91/vlm" / d.name / "bodies.json"))
        content = [img(R / "runs/r91/vlm" / d.name / "keys.jpg")]
        for x in info:
            content += [{"type": "text", "text": f"Option {x['option']}:"}, img(d / f"opt_{x['option']}.jpg")]
        content.append({"type": "text", "text": PROMPT.format(instr=b["instruction"], te=b["t_e"], k=len(info))})
        picks = []
        for _ in range(5):
            r = client.messages.create(model="claude-opus-5-5", max_tokens=16000, thinking={"type": "adaptive"},
                                       messages=[{"role": "user", "content": content}])
            text = "".join(x.text for x in r.content if x.type == "text").strip()
            m = re.findall(r"\d+", text.splitlines()[-1] if text else "")
            picks.append(int(m[-1]) if m else None)
        json.dump(picks, open(d / "choice.json", "w"))
        print(d.name, picks, flush=True)


def score():
    split = json.load(open(R / "runs/split_r88.json"))
    rows = []
    for d in sorted(O.iterdir()):
        if not (d / "choice.json").exists():
            continue
        info = {x["option"]: x for x in json.load(open(d / "cands.json"))}
        picks = [p for p in json.load(open(d / "choice.json")) if p in info]
        if not picks:
            continue
        ch = max(set(picks), key=picks.count)
        base = next((x["tpes"] for x in info.values() if x["source"] == "pred-bound"), None)
        if base is None:  # merged with another option: same paths
            base = info[1]["tpes"]
        rows.append({"id": d.name, "half": "dev" if d.name.split("__")[0] in split["dev"] else "test", "chosen": info[ch]["source"],
                     "tpes": info[ch]["tpes"], "oracle": max(x["tpes"] for x in info.values() if x["tpes"] is not None),
                     "bound": next((x["tpes"] for x in info.values() if x["source"] == "pred-bound"), None), "picks": picks})
    json.dump(rows, open(O / "score.json", "w"), indent=1)
    for h in ("dev", "test"):
        r = [x for x in rows if x["half"] == h and x["tpes"] is not None]
        print(h, "n", len(r), "VLM choice", round(float(np.mean([x["tpes"] for x in r])), 3),
              "oracle", round(float(np.mean([x["oracle"] for x in r])), 3), flush=True)
    for x in rows:
        print(f"{x['tpes']:+.2f} oracle {x['oracle']:+.2f} {x['chosen']:>10s} {x['picks']} {x['id']}", flush=True)


def paths():
    """the chosen option's paths (rebuilt exactly as in cands()) -> runs/r92/pred/<id>.npz, regions -> runs/r92/zones"""
    import r60
    import r91
    import tracks as TR
    (O / "pred").mkdir(exist_ok=True)
    (O / "zones").mkdir(exist_ok=True)
    rows = {x["id"]: x for x in json.load(open(O / "score.json"))}
    for i, (e, case, tgt) in r91.cases().items():
        if i not in rows:
            continue
        T, t_e = case["T"], case["t_e"]
        names = [n for n in case["inputs"] if n not in (TR.INS, tgt)]
        src = {n: TR.fill(case["inputs"][n]["uv"]).astype(np.float64) for n in names}
        nm = rows[i]["chosen"]
        if nm == "unchanged":
            p = src
        elif nm == "all still":
            p = {n: np.where(np.arange(T)[:, None] >= t_e, src[n][t_e], src[n]) for n in names}
        elif nm.startswith("pred-"):
            fl = {"pred-base": {}, "pred-bound": {"PHYS_FRAME": "1280x720"}, "pred-mom2": {"PHYS_FRAME": "1280x720", "PHYS_MOMENTUM": "2"}}[nm]
            q = predictor(case, fl)
            p = {n: q[n] for n in names if n in q}
        else:
            z = np.load(R / "runs" / nm.split("-")[1] / "pred" / f"{i}.npz")
            p = {n: z[n] for n in names if n in z.files}
        pred = dict(p)
        pred[tgt] = np.full((T, 2), np.nan)
        np.savez_compressed(O / "pred" / f"{i}.npz", **pred)
        td, box, movers = r60.zone_of(case, pred)
        zz = np.zeros((96, 360, 640), bool)
        if box:
            zz[:, box[1]:box[3], box[0]:box[2]] = True
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(zz.reshape(-1)))
        print(i, nm, box, flush=True)
    for f in (R / "runs/r81/zones").glob("*.npz"):
        if not (O / "zones" / f.name).exists():
            os.symlink(os.path.realpath(f), O / "zones" / f.name)


if __name__ == "__main__":
    {"cands": cands, "ask": ask, "score": score, "paths": paths}[sys.argv[1]]()
