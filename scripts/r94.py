"""Round 94 (pre-registered in RESEARCH.md): the VLM drives SET (property) edits through a per-object plan.
Format F3, per labelled object: "unchanged" (source track) or ["from", f, k] = source track until frame f, then k x the
source distance along the same path (k = 0 stops at f; k > 1 runs on past the path's end along its last heading, inside
the frame). The VLM does the physics; the harness does the geometry. Format ceiling with GT-best (f, k): 0.644 / 0.639
track-PES (dev / test) vs the round-85 predictor 0.123 / -0.128 (scripts/r94_oracle.py).
  frames (cosmos25)  -> runs/r94/vlm/<id>/{keys.jpg, bodies.json}
  ask    (vllm_q3vl, Claude API, R94_CALLS calls, 8 cases in parallel) -> runs/r94/vlm/<id>/answers.json
  score  (cosmos25)  -> runs/r94/pred/<id>.npz, runs/r94/track.json (track-PES per dev / test half)"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / os.environ.get("R94_OUT", "runs/r94")
BM = R / "data/benchmarks/PCVE-RigidBench-full"
COL = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (255, 128, 0), (0, 255, 0), (255, 0, 0), (0, 128, 255), (255, 255, 255)]


def cases():
    """one case at a time (all 92 with their masks do not fit in memory)"""
    import r85
    for i, e in r85.sets().items():
        case, why = r85.load85(e)
        if case is not None:
            case.pop("src_raw", None)
            yield i, e, case


def targets(case):
    import tracks as TR
    t = case["inputs"][TR.INS]["target"]
    return list(t) if isinstance(t, (list, tuple)) else [t]


def frames():
    import av
    from PIL import Image, ImageDraw, ImageFont
    import tracks as TR
    font = None
    for fp in ("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, 56)
            break
    if font is None:
        font = ImageFont.load_default(size=56)
    for i, e, case in cases():
        d = O / "vlm" / i
        if (d / "bodies.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        with av.open(str(BM / e["source_video"])) as c:
            src = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        T, t_e = case["T"], case["t_e"]
        names = [n for n in case["inputs"] if n != TR.INS]
        lab = {n: chr(65 + k) for k, n in enumerate(names)}
        ks = np.round(np.linspace(max(t_e - 2, 0), T - 1, 6)).astype(int)
        tiles = []
        for t in ks:
            im = Image.fromarray(src[min(t, len(src) - 1)]).convert("RGB")
            dr = ImageDraw.Draw(im)
            for j, n in enumerate(names):
                uv = TR.fill(case["inputs"][n]["uv"])[t]
                if np.isnan(uv[0]):
                    continue
                r = case["inputs"][n]["r"]
                col = COL[j % len(COL)]
                dr.ellipse([uv[0] - r, uv[1] - r, uv[0] + r, uv[1] + r], outline=col, width=4)
                tx, ty = uv[0] + r + 6, uv[1] - r - 10
                dr.rectangle([tx - 4, ty - 2, tx + 46, ty + 62], fill=(0, 0, 0))
                dr.text((tx, ty), lab[n], fill=col, font=font)
            dr.rectangle([0, 0, 330, 70], fill=(0, 0, 0))
            dr.text((8, 4), f"frame {t}", fill=(255, 255, 255), font=font)
            tiles.append(np.asarray(im.resize((640, 360))))
        grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
        Image.fromarray(grid).save(d / "keys.jpg", quality=88)
        json.dump({"labels": lab, "targets": [lab[n] for n in targets(case) if n in lab], "t_e": int(t_e),
                   "keyframes": [int(x) for x in ks], "instruction": e["prompts"]["quantitative"]["en"]},
                  open(d / "bodies.json", "w"), indent=1)
        print(i, lab, flush=True)


PROMPT = """You are predicting the physical consequence of an edit to a simulated video.
The image shows six frames of the ORIGINAL video in time order (frame numbers at the top left). Every tracked object is
circled and labelled with a letter.
Edit instruction: "{instr}"
The edit changes a physical property of object {tl} from frame {te} on; nothing else in the scene changes.

For every labelled object ({labels}), predict its motion in the EDITED video relative to the original:
- "unchanged": it moves exactly as in the original video.
- ["from", f, k]: it moves as in the original until frame f, then along the SAME path as in the original, but at every
  later frame it has covered k times the distance the original covers from frame f onwards. k = 0: it stops at frame f
  and stays there. 0 < k < 1: slower, it gets less far. k > 1: faster, it gets farther; past the end of its original
  path it keeps going straight in its last direction.
Reason physically about how this property change alters the changed object's own motion and every contact it has with
other objects (for example, a heavier striker drives what it hits farther, a heavier target is moved less, more
friction makes an object slow down and stop sooner, a stronger launch makes it travel farther and reach other objects
earlier). An object that never interacts with the changed object, directly or through a chain of contacts, is
"unchanged". f must be at least {te}; read frame numbers off the frame labels and interpolate between them.
Answer with a JSON object only, as the last line, for example:
{{"A": "unchanged", "B": ["from", 12, 0.5], "C": ["from", 30, 0]}}"""


def ask():
    import base64
    from concurrent.futures import ThreadPoolExecutor
    import anthropic
    client = anthropic.Anthropic(api_key=Path(os.path.expanduser("~/.anthropic_api_key")).read_text().strip(), max_retries=8)
    n_calls = int(os.environ.get("R94_CALLS", "5"))

    def one(d):
        out = d / "answers.json"
        if out.exists():
            return
        b = json.load(open(d / "bodies.json"))
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                "data": base64.standard_b64encode((d / "keys.jpg").read_bytes()).decode()}},
                   {"type": "text", "text": PROMPT.format(instr=b["instruction"], te=b["t_e"], tl=" and ".join(b["targets"]) or "?",
                                                          labels=", ".join(b["labels"].values()))}]
        if os.environ.get("R94_KIN") == "1" and (d / "kin.txt").exists():  # round 96: measured source kinematics
            content.insert(1, {"type": "text", "text": (d / "kin.txt").read_text()})
        answers = []
        for _ in range(n_calls):
            try:
                r = client.messages.create(model="claude-opus-5-5", max_tokens=16000, thinking={"type": "adaptive"},
                                           messages=[{"role": "user", "content": content}])
                text = "".join(x.text for x in r.content if x.type == "text")
                m = re.findall(r"\{[^{}]*\}", text)
                answers.append(json.loads(m[-1]) if m else {})
            except Exception as ex:  # noqa: BLE001
                print(d.name, "call failed", type(ex).__name__, flush=True)
                answers.append({})
        json.dump(answers, open(out, "w"), indent=1)
        print(d.name, answers, flush=True)
    ds = sorted(x for x in (O / "vlm").iterdir() if x.is_dir())
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, ds))


def scaled(u, f, k, T):
    """source track until f, then arc length from f scaled by k along the source polyline (past its end: last heading)."""
    out = u.copy()
    f = int(min(max(f, 0), T - 1))
    seg = np.linalg.norm(np.diff(u[f:T], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = cum[-1]
    head = np.zeros(2)
    for a in range(T - 1, f, -1):
        dd = u[a] - u[max(f, a - 6)]
        if np.linalg.norm(dd) > 3:
            head = dd / np.linalg.norm(dd)
            break
    for t in range(f, T):
        s = k * cum[t - f]
        if s <= tot and len(cum) > 1:
            j = min(int(np.searchsorted(cum, s, side="right") - 1), len(cum) - 2)
            w = (s - cum[j]) / (cum[j + 1] - cum[j]) if cum[j + 1] > cum[j] else 0.0
            out[t] = u[f + j] * (1 - w) + u[f + j + 1] * w
        else:
            out[t] = u[T - 1] + head * (s - tot)
        out[t] = np.clip(out[t], [0, 0], [1279, 719])
    return out


def plan_of(answers, labels, t_e):
    """per object: unchanged if most calls say so, else the median f and median k of the "from" answers"""
    inv = {v: k for k, v in labels.items()}
    votes = {}
    for a in answers:
        for L, how in a.items():
            if L not in inv:
                continue
            if how == "unchanged":
                votes.setdefault(inv[L], []).append(None)
            elif isinstance(how, list) and len(how) >= 3 and how[0] == "from":
                try:
                    votes.setdefault(inv[L], []).append((max(int(how[1]), t_e), max(float(how[2]), 0.0)))
                except (TypeError, ValueError):
                    pass
    plan = {}
    for n, v in votes.items():
        fr = [x for x in v if x is not None]
        if len(fr) * 2 <= len(v):
            plan[n] = "unchanged"
        else:
            plan[n] = (int(np.median([x[0] for x in fr])), float(np.median([x[1] for x in fr])))
    return plan


def score():
    import tracks as TR
    split = json.load(open(R / "runs/split_r88.json"))
    pred85 = json.load(open(R / "runs/r85/track.json"))
    res = {}
    (O / "pred").mkdir(parents=True, exist_ok=True)
    for i, e, case in cases():
        f = O / "vlm" / i / "answers.json"
        if not f.exists():
            continue
        b = json.load(open(O / "vlm" / i / "bodies.json"))
        T, t_e = case["T"], case["t_e"]
        plan = plan_of(json.load(open(f)), b["labels"], t_e)
        pred = {}
        for n in case["inputs"]:
            if n == TR.INS:
                continue
            u = TR.fill(case["inputs"][n]["uv"]).astype(np.float64)
            p = plan.get(n, "unchanged")
            pred[n] = u if p == "unchanged" or np.isnan(u).any() else scaled(u, p[0], p[1], T)
            if os.environ.get("R94_GEOM") == "G1" and isinstance(p, tuple):
                # round 98: never past the end of the observed source path (V94 extrapolated in image pixels along
                # the last heading: the volleyball flew up into the sofa by frame 9, curling stones off the sheet)
                seg = np.linalg.norm(np.diff(u[p[0]:T], axis=0), axis=1)
                cum = np.concatenate([[0.0], np.cumsum(seg)])
                for t in range(p[0], T):
                    if p[1] * cum[t - p[0]] > cum[-1]:
                        pred[n][t] = u[T - 1]
        np.savez_compressed(O / "pred" / f"{i}.npz", **pred)
        if not case.get("gt"):
            continue
        noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
        tp, t0 = TR.track_error(pred, case), TR.track_error(noedit, case)
        if t0 == t0 and tp == tp:
            res[i] = {"half": "dev" if e["scene"] in split["dev"] else "test", "tpes": max(-1.0, 1 - tp / max(t0, 1e-9)),
                      "pred85": pred85.get(i, {}).get("track_pes"),
                      "plan": {b["labels"][n]: (p if p == "unchanged" else list(p)) for n, p in plan.items()}}
    json.dump(res, open(O / "track.json", "w"), indent=1)
    for h in ("dev", "test"):
        ks = [k for k, v in res.items() if v["half"] == h]
        print(h, "n", len(ks), "VLM-F3", round(float(np.mean([res[k]["tpes"] for k in ks])), 3), "pred85",
              round(float(np.mean([res[k]["pred85"] for k in ks if res[k]["pred85"] is not None])), 3), flush=True)
    for k, v in sorted(res.items(), key=lambda x: x[1]["tpes"]):
        print(f"{v['tpes']:+.2f} (pred85 {v['pred85'] if v['pred85'] is None else round(v['pred85'], 2)}) {k} {v['plan']}", flush=True)


def zones():
    """(cosmos25) regions from the F3 paths, the round-85 rule (r60.zone_of) -> runs/r94/zones, zones.json"""
    import r60
    import r85
    (O / "zones").mkdir(parents=True, exist_ok=True)
    zinfo = {}
    for i, e in r85.sets().items():
        f = O / "pred" / f"{i}.npz"
        if not f.exists():
            continue
        case, _ = r85.load85(e)
        pz = np.load(f)
        pred = {k: pz[k] for k in pz.files}
        td, box, movers = r60.zone_of(case, pred)
        z = np.zeros((96, 360, 640), bool)
        if box:
            z[:, box[1]:box[3], box[0]:box[2]] = True
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(z.reshape(-1)))
        zinfo[i] = {"box": box, "t_e_pred": td if td is not None else case["t_e"], "movers": movers}
    json.dump(zinfo, open(O / "zones.json", "w"), indent=1)
    print("zones", len(zinfo), flush=True)


def _as_r85():
    """run round 85's proxy / root with runs/r94 as their output dir (pred, zones.json, inputs_QZ, h3_<arm>)"""
    import r85
    if not (O / "static.json").exists():
        os.symlink(os.path.realpath(R / "runs/r85/static.json"), O / "static.json")
    r85.O = O
    if os.environ.get("R94_GEOM") == "G1":  # round 98: depth-consistent sprites in the SET proxy
        os.environ["TR_SPRITE"] = "nearest"
    return r85


if __name__ == "__main__":
    if sys.argv[1] == "proxy":
        _as_r85().proxy()
    elif sys.argv[1] == "root":
        _as_r85().root(sys.argv[2], sys.argv[3])
    else:
        {"frames": frames, "ask": ask, "score": score, "zones": zones}[sys.argv[1]]()
