"""Round 85 (pre-registered in RESEARCH.md): predictor bug fixes on the 92 PCVE parameter (SET) edits. No thresholds are
tuned; each fix makes the edit reach the predictor at all:
  (1) target resolution: role words (rolling / moving / falling / launched -> the track moving most over t_e..t_e+8;
      target / stationary / resting -> the one moving least), a colour word whose noun names no track is matched by
      colour over all tracks, and colour is read from the 30 % most saturated mask pixels (curling stones are grey
      bodies with coloured handles); a plural noun with no track of that kind is resolved by colour over all tracks too.
  (2) "SET x.prop TO v": parsed; for restitution the factor is v / the source's measured restitution (predictor).
  (3) a target the tracker never followed (a static block): GroundingDINO box of its name at t_e -> a static body.
  (4) restitution edits: the edited body is freed 2 frames before its first source bounce (track_physics2d flag),
      otherwise it replays the source bounce.
  static  (PCVE eval env, GPU)  -> runs/r85/static.json
  predict (cosmos25, CPU)       -> runs/r85/pred/<id>.npz, zones/<id>.npz, zones.json, track.json
  proxy   (cosmos25, CPU)       -> runs/r85/inputs_QZ/<id> (prompt as round 60) and inputs_QZp/<id> (r84-style caption)
  root ARM BASE                 -> predictions/s2_<ARM>"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r85"
BM = R / "data/benchmarks/PCVE-RigidBench-full"
ROLE_MOVE = ("rolling", "moving", "falling", "launched", "striker", "cue")
ROLE_REST = ("target", "stationary", "resting", "struck")


def sets():
    import r60
    return {i: e for i, e in r60.manifest().items() if e["edit_kind"] == "SET"}


def first_frames(e, upto=40):
    import av
    fr = {}
    with av.open(str(BM / e["source_video"])) as c:
        for k, f in enumerate(c.decode(video=0)):
            fr[k] = f.to_ndarray(format="rgb24")
            if k >= upto:
                break
    return fr


def colour_of(st, n, fr):
    import cv2
    import oracle_sprites as OS
    a = st[n]["area"]
    ts = [t for t in range(min(len(a), 40)) if a[t] > 0]
    if not ts:
        return None
    img = fr[ts[0]]
    m = OS.full(st[n]["mask"][ts[0]], img.shape[1], img.shape[0]).astype(bool)
    if m.sum() < 20:
        return None
    px = img[m].reshape(-1, 3)
    sat = cv2.cvtColor(px[None].astype(np.uint8), cv2.COLOR_RGB2HSV)[0][:, 1]
    top = px[sat >= np.quantile(sat, 0.7)]
    return top.mean(0) / 255.0


def resolve85(tgt, inputs, st, e, t_e):
    import r60
    names = [n for n in inputs if not n.startswith("__")]
    if not tgt:
        return None
    old = r60.resolve(tgt, inputs, st, e)  # amendment: the round-60 rules first (size words); new rules only where it fails
    if old is not None:
        return old
    sub = [n for n in names if tgt in n or n in tgt]
    if len(sub) == 1:
        return sub[0]
    w = tgt.split("_")

    def motion(n):
        uv = inputs[n]["uv"]
        seg = uv[t_e:t_e + 9]
        seg = seg[~np.isnan(seg[:, 0])]
        return float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 1 else 0.0
    if any(r in w for r in ROLE_MOVE) and len(names) >= 2:
        return max(names, key=motion)
    if any(r in w for r in ROLE_REST) and len(names) >= 2:
        return min(names, key=motion)
    col = w[0] if w[0] in r60.PAL else None
    kind = w[-1]
    plural = kind.endswith("s") and not any(kind[:-1] in n for n in names) and not any(kind in n for n in names)
    if tgt.endswith("s") and any(tgt[:-1] in n for n in names):
        return [n for n in names if tgt[:-1] in n]
    cand = [n for n in names if kind in n]
    if col is None:
        if plural:
            return names
        return cand[0] if len(cand) == 1 else None
    if not cand:  # the noun names no track (red_ball among marbles): colour over all tracks
        cand = names
    if len(cand) < 2:
        return cand[0] if cand else None
    fr = first_frames(e)
    score = {}
    for n in cand:
        c = colour_of(st, n, fr)
        if c is not None:
            score[n] = float(np.linalg.norm(c - np.array(r60.PAL[col])))
    if not score:
        return None
    s = sorted(score.items(), key=lambda x: x[1])
    if len(s) > 1 and s[1][1] - s[0][1] < 0.05:
        return None
    return s[0][0]


def load85(e):
    """r60.load with resolve85, TO parsing and static bodies (runs/r85/static.json)."""
    import oracle_sprites as OS
    import tracks as TR
    gts = sorted(OS.CACHE.glob(f"{e['scene']}__{e['case_id']}__*.v2.npz"))
    key = gts[0].name.split("__")[-1] if gts else None
    sf = OS.CACHE / f"{e['scene']}__SRC__{e['source_case_id']}__{key}" if key else None
    if sf is None or not sf.exists():
        c = sorted(OS.CACHE.glob(f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz"),
                   key=lambda f: -len({k.split("__")[0] for k in np.load(f).files}))
        if not c:
            return None, "no source tracks"
        sf = c[0]
    st = TR.dedupe(OS.tracks(sf))
    inputs = {n: {"uv": TR._nan_uv(st[n]), "r": TR._radius(st[n]["area"])} for n in st if (st[n]["area"] > 0).any()}
    T = len(next(iter(st.values()))["uv"])
    t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
    i = f"{e['scene']}__{e['case_id']}"
    stat = json.load(open(O / "static.json")) if (O / "static.json").exists() else {}
    tgt = e.get("object_id")
    if tgt not in inputs:
        r = resolve85(tgt, inputs, st, e, t_e)
        if r is None and i in stat and stat[i].get("box"):
            x0, y0, x1, y1 = stat[i]["box"]
            uv = np.tile(np.array([[(x0 + x1) / 2, (y0 + y1) / 2]], np.float32), (T, 1))
            inputs[tgt] = {"uv": uv, "r": float(np.sqrt((x1 - x0) * (y1 - y0) / np.pi))}
            r = tgt
        tgt = r
    if tgt is None:
        return None, f"target {e.get('object_id')} not resolved among tracks {sorted(inputs)}"
    m = re.search(r"SET\s+\S+\.(\w+)\s+(TIMES|TO)\s+([0-9.]+)", e["edit_dsl"])
    if not m:
        return None, f"unparsed {e['edit_dsl']}"
    ins = {"op": "set", "target": tgt, "prop": m.group(1), "factor": float(m.group(3)) if m.group(2) == "TIMES" else 1.0,
           "discs": []}  # amendment: restitution freeing withdrawn (no gravity)
    if m.group(2) == "TO":
        ins["to"] = float(m.group(3))
    inputs[TR.INS] = ins
    case = {"e": e, "t_e": t_e, "T": T, "W": 1280, "H": 720, "src_raw": st, "inputs": inputs}
    if gts:
        gt = TR.dedupe(OS.tracks(gts[0]))
        pair = OS.match(gt, st, f=t_e)
        case["gt"] = {s: TR._nan_uv(gt[g]) for g, s in pair.items() if s is not None and s in inputs}
    return case, None


def static():
    """GroundingDINO box (frame t_e) for SET targets that no rule resolves (never tracked: static bodies)."""
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    import oracle_sprites as OS
    import tracks as TR
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").to("cuda").eval()
    O.mkdir(parents=True, exist_ok=True)
    out = {}
    for i, e in sets().items():
        c = sorted(OS.CACHE.glob(f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz"),
                   key=lambda f: -len({k.split("__")[0] for k in np.load(f).files}))
        if not c:
            continue
        st = TR.dedupe(OS.tracks(c[0]))
        inputs = {n: {"uv": TR._nan_uv(st[n]), "r": TR._radius(st[n]["area"])} for n in st if (st[n]["area"] > 0).any()}
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        tgt = e.get("object_id")
        if tgt in inputs or resolve85(tgt, inputs, st, e, t_e) is not None:
            continue
        fr = first_frames(e, upto=t_e + 1)[t_e]
        phrase = tgt.replace("_", " ")
        img = Image.fromarray(fr)
        with torch.inference_mode():
            inp = proc(images=img, text=phrase + ".", return_tensors="pt").to("cuda")
            r = proc.post_process_grounded_object_detection(gd(**inp), threshold=0.25, text_threshold=0.25, target_sizes=[img.size[::-1]])[0]
        b = r["boxes"].cpu().numpy()
        sc = r["scores"].cpu().numpy()
        out[i] = {"phrase": phrase, "box": b[int(np.argmax(sc))].tolist() if len(b) else None,
                  "score": float(sc.max()) if len(sc) else None, "frame_size": [fr.shape[1], fr.shape[0]]}
        print(i, out[i], flush=True)
    json.dump(out, open(O / "static.json", "w"), indent=1)


def predict():
    import r60
    import track_physics2d as PH
    import tracks as TR
    (O / "pred").mkdir(parents=True, exist_ok=True)
    (O / "zones").mkdir(exist_ok=True)
    old = json.load(open(R / "runs/r60/track.json"))
    rows, zinfo = {}, {}
    for i, e in sets().items():
        case, why = load85(e)
        if case is None:
            rows[i] = {"skip": why}
            print(i, "SKIP", why, flush=True)
            continue
        pred = PH.predict(case["inputs"], case["t_e"], case["T"])
        np.savez_compressed(O / "pred" / f"{i}.npz", **{k: v for k, v in pred.items()})
        r = {"target": case["inputs"][TR.INS]["target"], "prop": case["inputs"][TR.INS]["prop"], "old": old.get(i, {}).get("track_pes")}
        if case.get("gt"):
            noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
            te_p, te_0 = TR.track_error(pred, case), TR.track_error(noedit, case)
            r["track_pes"] = round(max(-1.0, 1 - te_p / max(te_0, 1e-9)), 3) if te_0 == te_0 and te_p == te_p else None
        td, box, movers = r60.zone_of(case, pred)
        z = np.zeros((96, 360, 640), bool)
        if box:
            z[:, box[1]:box[3], box[0]:box[2]] = True
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(z.reshape(-1)))
        zinfo[i] = {"box": box, "t_e_pred": td if td is not None else case["t_e"], "movers": movers}
        rows[i] = r
        print(i, r, flush=True)
    json.dump(rows, open(O / "track.json", "w"), indent=1)
    json.dump(zinfo, open(O / "zones.json", "w"), indent=1)
    v_new = [r["track_pes"] for r in rows.values() if r.get("track_pes") is not None]
    v_old = [old[i]["track_pes"] for i in sets() if old.get(i, {}).get("track_pes") is not None]
    print("track-PES mean: r85", round(float(np.mean(v_new)), 3), "n", len(v_new), "| r60", round(float(np.mean(v_old)), 3), "n", len(v_old),
          "| skipped r85", sum(1 for r in rows.values() if "skip" in r), flush=True)


def proxy():
    """r60.proxy for the SET edits with runs/r85 predictions (s2_T is not written)."""
    import r30_inputs as R30
    import r55_prep as P5
    import r60
    import tracks as TR
    zi = json.load(open(O / "zones.json"))
    cap = R / "runs/r85/prompts"
    for i, e in sets().items():
        d = r60.PIN / i
        oz, op_ = O / "inputs_QZ" / i, O / "inputs_QZp" / i
        if (oz / "src.mp4").exists() or i not in zi:
            continue
        case, _ = load85(e)
        import eval_pcve_paste as E
        case["src"] = E.read(BM / e["source_video"])
        case["paste"] = case["src"]
        case["H"], case["W"] = case["src"].shape[1:3]
        pz = np.load(O / "pred" / f"{i}.npz")
        vid = TR.render(case, {k: pz[k] for k in pz.files})
        small = P5.small(vid)
        meta = json.load(open(d / "meta.json"))
        meta["t_e"] = int(zi[i]["t_e_pred"])
        meta["arm"] = "r85 QZ (predictor fixes)"
        for od, prompt in ((oz, d / "prompt.txt"), (op_, cap / f"{i}.txt")):
            od.mkdir(parents=True, exist_ok=True)
            R30.write(od / "src.mp4", small)
            if not (od / "none.mp4").exists():
                os.symlink(os.path.realpath(d / "none.mp4"), od / "none.mp4")
            if prompt.exists():
                (od / "prompt.txt").write_text(prompt.read_text())
            json.dump(meta, open(od / "meta.json", "w"))
        print("proxy", i, flush=True)


def root(arm, base):
    import av
    from PIL import Image
    for i, e in sets().items():
        p = O / f"h3_{arm}" / f"{i}__f1_s42.npz"
        dst = R / f"runs/r55/eval_root/predictions/s2_{arm}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            old = R / f"runs/r55/eval_root/predictions/s2_{base}/videos" / e["scene"] / f"{e['case_id']}.mp4"
            if old.exists():
                os.symlink(os.path.realpath(old), dst)
            continue
        g = np.load(p)["gen"]
        with av.open(str(dst), "w") as c:
            s = c.add_stream("libx264", rate=24)
            s.width, s.height, s.pix_fmt = 1280, 720, "yuv420p"
            s.options = {"crf": "18"}
            for f in g[:96]:
                for pk in s.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                    c.mux(pk)
            for pk in s.encode():
                c.mux(pk)
    print("root", arm, "done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "root":
        root(sys.argv[2], sys.argv[3])
    else:
        {"static": static, "predict": predict, "proxy": proxy}[sys.argv[1]]()
