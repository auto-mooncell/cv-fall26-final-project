"""Round 91 (pre-registered in RESEARCH.md): the VLM drives the delete consequence; the harness turns its output into
paths. Format F2: per object a discrete decision, from the source keyframes (objects labelled A, B, ...) and the
edited frame (target removed):
  unchanged -> its source track;  still -> stays at its frame-t_e position;
  continue  -> its source track until it first comes within reach of the removed object (distance < 1.15 x radius sum),
               then a straight line at its pre-contact velocity (median velocity of frames t_c-6..t_c-2), the scene's
               decay (track_physics2d.decay_rate), stopping at the frame edge.
  frames (cosmos25)     -> runs/r91/vlm/<id>/{keys.jpg, edited.jpg, bodies.json}
  ask    (vllm_q3vl env, Claude API, 3 calls) -> runs/r91/vlm/<id>/answers.json
  score  (cosmos25)     -> runs/r91/pred/<id>.npz, runs/r91/track.json (track-PES, dev / test halves)"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / os.environ.get("R91_OUT", "runs/r91")  # F2b writes runs/r91b (frames linked from r91)
BM = R / "data/benchmarks/PCVE-RigidBench-full"
COL = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (255, 128, 0), (0, 255, 0), (255, 0, 0), (0, 128, 255), (255, 255, 255)]


def cases():
    import r60
    orc = json.load(open(os.environ.get("R77_ORACLE", str(R / "runs/r77/oracle.json"))))
    out = {}
    for i, e in r60.manifest().items():
        if e["edit_kind"] != "DELETE" or not orc.get(i, {}).get("oracle"):
            continue
        if os.environ.get("R91_ONLY") and i not in os.environ["R91_ONLY"].split(","):  # round 93: new cases only
            continue
        e2 = dict(e)
        e2["object_id"] = orc[i]["oracle"]
        case, why = r60.load(e2)
        if case is not None:
            out[i] = (e, case, orc[i]["oracle"])
    return out


def frames():
    import av
    from PIL import Image, ImageDraw, ImageFont
    import tracks as TR
    font = None
    for fp in ("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
               "/usr/share/fonts/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, 56)
            break
    if font is None:
        font = ImageFont.load_default(size=56)
    for i, (e, case, tgt) in cases().items():
        d = O / "vlm" / i
        d.mkdir(parents=True, exist_ok=True)
        with av.open(str(BM / e["source_video"])) as c:
            src = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        T, t_e = case["T"], case["t_e"]
        names = [n for n in case["inputs"] if n != TR.INS]
        lab = {}
        k = 0
        for n in names:
            if n == tgt:
                lab[n] = "X"
            else:
                lab[n] = chr(65 + k)
                k += 1
        ks = np.round(np.linspace(max(t_e - 2, 0), T - 1, 6)).astype(int)
        tiles = []
        for t in ks:
            im = Image.fromarray(src[min(t, len(src) - 1)]).convert("RGB")
            dr = ImageDraw.Draw(im)
            for j, n in enumerate(names):
                uv = TR.fill(case["inputs"][n]["uv"])[t]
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
        cond = next((p for p in (R / "runs/r84/inputs_QZ" / i / "none.mp4", R / "runs/r80/inputs_QZ93c" / i / "none.mp4") if p.exists()), None)
        if cond is not None:
            with av.open(str(cond)) as c:
                cf = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
            Image.fromarray(cf[min(t_e + 2, len(cf) - 1)]).resize((960, 540)).save(d / "edited.jpg", quality=88)
        json.dump({"labels": lab, "target": tgt, "t_e": int(t_e), "keyframes": [int(x) for x in ks],
                   "instruction": e["prompts"]["quantitative"]["en"]}, open(d / "bodies.json", "w"), indent=1)
        print(i, lab, flush=True)


PROMPT = """You are predicting the physical consequence of an edit to a simulated video.
Image 1 (keys.jpg): six frames of the ORIGINAL video in time order (frame numbers at the top left). Every tracked object
is circled and labelled with a letter; the object labelled X is the one the edit removes.
Image 2 (edited.jpg, if present): a frame of the EDITED video just after the edit: X is gone.
Edit instruction: "{instr}" (X is removed from frame {te} onwards and no longer exists.)

For every other labelled object ({labels}), decide what it does in the EDITED video:
- "unchanged": it moves exactly as in the original video (X never touched it, directly or through a chain of contacts).
- "still": it stays where it is at frame {te} and never moves afterwards (in the original it was set in motion only because
  X, or something X pushed, hit it).
- "continue": it moves as in the original until the moment it would have touched X, then keeps going in the same
  direction and speed, because X is no longer there to stop or deflect it.
Think about each contact in the original video: which object actually touched which (an object passing in front of
another, nearer the camera, has not touched it). For "continue", also give the frame number at which X first touched
that object in the original video (read it off the frame labels; interpolate between keyframes).
Answer with a JSON object only, as the last line, for example:
{{"A": "unchanged", "B": "still", "C": ["continue", 23]}}"""


PROMPT_E = PROMPT.replace(
    'Answer with a JSON object only, as the last line, for example:',
    'Be conservative: removing X changes an object ONLY if, in the original video, X (or an object X set in motion) '
    'visibly touches it. For every "still" or "continue" you must be able to name the frame where that contact is '
    'visible in the keyframes; if you cannot point to such a frame, the answer is "unchanged". Also give the frame for '
    '"still", as ["still", frame]. ' + chr(10) + 'Answer with a JSON object only, as the last line, for example:')


def ask():
    import base64
    import anthropic
    client = anthropic.Anthropic(api_key=Path(os.path.expanduser("~/.anthropic_api_key")).read_text().strip(), max_retries=5)
    for d in sorted((O / "vlm").iterdir()):
        out = d / "answers.json"
        if out.exists():
            continue
        b = json.load(open(d / "bodies.json"))
        others = [v for v in b["labels"].values() if v != "X"]
        content = []
        for name in ("keys.jpg", "edited.jpg"):
            if (d / name).exists():
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                            "data": base64.standard_b64encode((d / name).read_bytes()).decode()}})
        content.append({"type": "text", "text": (PROMPT_E if os.environ.get("R91_EVID") == "1" else PROMPT).format(instr=b["instruction"], te=b["t_e"], labels=", ".join(others))})
        if os.environ.get("R91_KIN") == "1" and (d / "kin.txt").exists():  # round 96: measured source kinematics
            content.insert(len(content) - 1, {"type": "text", "text": (d / "kin.txt").read_text()})
        answers = []
        for k in range(int(os.environ.get("R91_CALLS", "3"))):
            r = client.messages.create(model="claude-opus-5-5", max_tokens=16000, thinking={"type": "adaptive"},
                                       messages=[{"role": "user", "content": content}])
            text = "".join(x.text for x in r.content if x.type == "text")
            m = re.findall(r"\{[^{}]*\}", text)
            try:
                answers.append(json.loads(m[-1]) if m else {})
            except Exception:
                answers.append({})
        json.dump(answers, open(out, "w"), indent=1)
        print(d.name, answers, flush=True)


def plan_paths(case, tgt, plan, tcs=None):
    import track_physics2d as PH
    import tracks as TR
    T, t_e = case["T"], case["t_e"]
    names = [n for n in case["inputs"] if n != TR.INS]
    raw = {n: TR.fill(case["inputs"][n]["uv"]).astype(np.float64) for n in names}
    rad = {n: case["inputs"][n]["r"] for n in names}
    d = PH.decay_rate({n: PH.smooth(raw[n]) for n in names})
    out = {}
    for n in names:
        if n == tgt:
            out[n] = np.full((T, 2), np.nan)
            continue
        p = raw[n].copy()
        how = plan.get(n, "unchanged")
        if how == "still":
            p[t_e:] = raw[n][t_e]
        elif how == "continue":
            dist = np.linalg.norm(raw[n] - raw[tgt], axis=1)
            hit = [t for t in range(t_e, T) if dist[t] < 1.15 * (rad[n] + rad[tgt])]
            if tcs and n in tcs:  # F2b: the VLM's contact frame
                hit = [int(np.clip(tcs[n], t_e, T - 1))]
            if hit and os.environ.get("R91_VERIFY") == "1":
                # F2g: the harness checks the VLM's contact against the source track: if the body's source velocity
                # does not change around that frame (speed within 25 %, direction within 15 deg), the contact had no
                # effect and its source path stands
                g = np.gradient(raw[n], axis=0)
                tc0 = hit[0]
                vb = np.median(g[max(tc0 - 6, 0):max(tc0 - 1, 1)], axis=0)
                va = np.median(g[min(tc0 + 2, T - 1):min(tc0 + 9, T)], axis=0) if tc0 + 2 < T else vb
                nb, na = np.linalg.norm(vb), np.linalg.norm(va)
                cosang = float(np.dot(vb, va) / max(nb * na, 1e-6))
                if nb > 0.5 and abs(na - nb) < 0.25 * nb and cosang > np.cos(np.radians(15)):
                    hit = []
            if hit:
                tc = hit[0]
                v = np.median(np.gradient(raw[n], axis=0)[max(tc - 6, 0):max(tc - 1, 1)], axis=0)
                dd = d
                if os.environ.get("R91_OWNDECAY") == "1":  # F2c: the body's own braking before the contact
                    sp = np.linalg.norm(np.gradient(raw[n], axis=0), axis=1)[max(tc - 12, 0):max(tc - 1, 1)]
                    rr = sp[1:] / np.maximum(sp[:-1], 1e-6)
                    rr = rr[(sp[:-1] > 1.0) & (rr > 0.7) & (rr < 1.05)]
                    dd = float(np.clip(np.median(rr), 0.85, 1.0)) if len(rr) >= 3 else d
                pos = raw[n][tc].copy()
                acc = np.zeros(2)
                if os.environ.get("R91_QUAD") == "1":  # F2f: constant acceleration fitted on the 8 pre-contact frames
                    seg = raw[n][max(tc - 8, 0):tc + 1]
                    if len(seg) >= 5:
                        tt = np.arange(len(seg)) - (len(seg) - 1)
                        cx, cy = np.polyfit(tt, seg[:, 0], 2), np.polyfit(tt, seg[:, 1], 2)
                        v = np.array([cx[1], cy[1]])
                        acc = 2 * np.array([cx[0], cy[0]])
                        if np.linalg.norm(acc) < 0.15:
                            acc = np.zeros(2)
                for t in range(tc, T):
                    p[t] = pos
                    pos = np.clip(pos + v, [0, 0], [1280, 720])
                    if pos[0] in (0, 1280) or pos[1] in (0, 720):
                        v = np.zeros(2); acc = np.zeros(2)
                    v = v * dd + acc
        out[n] = p
    return out


def score():
    import tracks as TR
    split = json.load(open(R / "runs/split_r88.json"))
    res = {}
    for i, (e, case, tgt) in cases().items():
        f = O / "vlm" / i / "answers.json"
        if not f.exists():  # round 93: build the path even without a GT pairing (only the track metric needs it)
            continue
        b = json.load(open(O / "vlm" / i / "bodies.json"))
        inv = {v: k for k, v in b["labels"].items()}
        votes, frames_ = {}, {}
        for a in json.load(open(f)):
            for L, how in a.items():
                fr = None
                if isinstance(how, list) and how:
                    how, fr = how[0], (how[1] if len(how) > 1 else None)
                if L in inv and how in ("unchanged", "still", "continue"):
                    votes.setdefault(inv[L], []).append(how)
                    if how == "continue" and isinstance(fr, (int, float)):
                        frames_.setdefault(inv[L], []).append(int(fr))
        plan = {n: max(set(v), key=v.count) for n, v in votes.items()}
        mv = int(os.environ.get("R91_MINVOTES", "0"))  # F2d: a change only if at least mv calls agree, else unchanged
        if mv:  # round 105: unanimity whatever the number of answers (5 API calls, or 1 answer)
            mv_eff = {n: min(mv, len(v)) for n, v in votes.items()}
            plan = {n: (h if h == "unchanged" or votes[n].count(h) >= mv_eff[n] else "unchanged") for n, h in plan.items()}
        tcs = {n: int(np.median(v)) for n, v in frames_.items()}
        pred = plan_paths(case, tgt, plan, tcs)
        (O / "pred").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(O / "pred" / f"{i}.npz", **pred)
        if not case.get("gt"):
            continue
        noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
        tp, t0 = TR.track_error(pred, case), TR.track_error(noedit, case)
        if t0 == t0 and tp == tp:
            res[i] = {"half": "dev" if e["scene"] in split["dev"] else "test", "tpes": max(-1.0, 1 - tp / max(t0, 1e-9)),
                      "plan": {b["labels"][n]: h for n, h in plan.items()}}
    json.dump(res, open(O / "track.json", "w"), indent=1)
    base = json.load(open(R / "runs/r88/track_bound.json"))
    for h in ("dev", "test"):
        ks = [k for k, v in res.items() if v["half"] == h and k in base]
        print(h, "n", len(ks), "VLM-F2", round(float(np.mean([res[k]["tpes"] for k in ks])), 3),
              "predictor(BOUND)", round(float(np.mean([base[k]["tpes"] for k in ks])), 3), flush=True)
    for k, v in sorted(res.items()):
        print(f"{v['tpes']:+.2f} (pred {base.get(k, {}).get('tpes', float('nan')):+.2f}) {k} {v['plan']}", flush=True)


def zones():
    """regions for the VLM paths (r60.zone_of, as round 60 / 81) + links to the round-81 zones for the other cases"""
    import r60
    (O / "zones").mkdir(parents=True, exist_ok=True)
    for i, (e, case, tgt) in cases().items():
        f = O / "pred" / f"{i}.npz"
        if not f.exists():
            continue
        pz = np.load(f)
        pred = {k: pz[k] for k in pz.files}
        td, box, movers = r60.zone_of(case, pred)
        z = np.zeros((96, 360, 640), bool)
        if box:
            z[:, box[1]:box[3], box[0]:box[2]] = True
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(z.reshape(-1)))
        print(i, box, movers, flush=True)
    for f in (R / "runs/r81/zones").glob("*.npz"):
        if not (O / "zones" / f.name).exists():
            os.symlink(os.path.realpath(f), O / "zones" / f.name)


if __name__ == "__main__":
    {"frames": frames, "ask": ask, "score": score, "zones": zones}[sys.argv[1]]()
