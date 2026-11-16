"""Round 60: the path without the answer on PCVE-RigidBench. Path, region and divergence frame are predicted from the
source video's tracks + the instruction (edit_dsl) with the image-plane physics (src/track_physics2d.py, op set/delete),
then (a) composited as a proxy video (arm T), (b) injected into H3 inside the oracle region (Q85) or the predicted
region with the predicted divergence frame (QZ85).
  predict        -> runs/r60/pred/<id>.npz (pred tracks), runs/r60/track.json (track-PES vs GT tracks; diagnostics only),
                    runs/r60/zones/<id>.npz + runs/r60/zones.json (predicted region / divergence frame)
  proxy [i n]    -> proxy videos: runs/r55/eval_root/predictions/s2_T/videos (1280x720) and runs/r60/inputs_Q/<id>/src.mp4
                    (960x544); inputs_Q = inputs_P links + proxy, inputs_QZ = inputs_Q with the predicted t_e (shard i of n)
  root A         -> runs/r55/eval_root/predictions/s2_<A>/videos from runs/r60/h3_<A>
  summary        -> runs/r60/s60.json
Run with cosmos25 + cv."""
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
BM = R / "data/benchmarks/PCVE-RigidBench-full"
ER = R / "runs/r55/eval_root"
O = R / "runs/r60"
PIN = R / "runs/r55b/s2/inputs_P"
DEV = 6.0  # px at 1280: a predicted track has left its source track


def manifest():
    return {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(BM / "benchmark_manifest.json"))["edits"]}


def load(e, video=False):
    """Inputs from the source tracks + the parsed instruction; GT tracks only as labels for track-PES."""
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
    tgt = e.get("object_id")
    if e["edit_kind"] == "ADD":
        return None, "ADD (oracle paste; not in this round's predictor)"
    if tgt not in inputs:
        tgt = resolve(tgt, inputs, st, e)
        if tgt is None or (e["edit_kind"] == "DELETE" and not isinstance(tgt, str)):
            return None, f"target {e.get('object_id')} not resolved among tracks {sorted(inputs)}"
    if e["edit_kind"] == "DELETE":
        inputs[TR.INS] = {"op": "delete", "target": tgt, "discs": []}
    else:
        m = re.search(r"SET\s+\S+\.(\w+)\s+TIMES\s+([0-9.]+)", e["edit_dsl"])
        if not m:
            return None, f"unparsed {e['edit_dsl']}"
        inputs[TR.INS] = {"op": "set", "target": tgt, "prop": m.group(1), "factor": float(m.group(2)), "discs": []}
    case = {"e": e, "t_e": t_e, "T": T, "W": 1280, "H": 720, "src_raw": st, "inputs": inputs}
    if gts:
        gt = TR.dedupe(OS.tracks(gts[0]))
        pair = OS.match(gt, st, f=t_e)
        lab = {s: TR._nan_uv(gt[g]) for g, s in pair.items() if s is not None and s in inputs}
        if e["edit_kind"] == "DELETE" and tgt in lab:
            lab[tgt] = lab[tgt].copy()
            lab[tgt][t_e:] = np.nan
        case["gt"] = lab
    if video:
        import eval_pcve_paste as E
        case["src"] = E.read(BM / e["source_video"])
        case["paste"] = case["src"]
        case["H"], case["W"] = case["src"].shape[1:3]
    return case, None


PAL = {"red": (0.80, 0.15, 0.15), "blue": (0.15, 0.30, 0.85), "white": (0.90, 0.90, 0.90), "yellow": (0.85, 0.80, 0.15),
       "green": (0.20, 0.65, 0.25), "purple": (0.50, 0.20, 0.65), "orange": (0.90, 0.50, 0.10)}


ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "last": -1}


def resolve(tgt, inputs, st, e):
    """Generic tracker names (mallet_0, stone_1, bowling_pin_3): a stand-in for grounding the named object on the source
    video. Plural -> every track of that kind (group edit); '<colour>_<kind>' -> the track of that kind whose mean
    mask colour on its first visible source frame is nearest the colour word. No edited video is used."""
    import re as _re
    names = [n for n in inputs if not n.startswith("__")]
    if not tgt:
        return None
    # design audit 11-15: '<kind>_<k>' (domino_2) matched the tracker name containing the digit (domino_002 = the THIRD
    # domino; tracker names are 0-based). The instruction's ordinal word decides: k-th body of that kind in tracker order.
    mo = _re.fullmatch(r"([a-z]+)_(\d+)", tgt)
    ins = ((e.get("prompts") or {}).get("quantitative") or {}).get("en", "").lower()
    ordw = [w for w in ORD if _re.search(r"\b" + w + r"\b", ins)]
    if mo and ordw:
        same = sorted(n for n in names if _re.fullmatch(mo.group(1) + r"_\d+", n))
        k = ORD[ordw[0]]
        if same and (k == -1 or k <= len(same)):
            return same[k - 1] if k > 0 else same[-1]
    sub = [n for n in names if tgt in n or n in tgt]
    if len(sub) == 1:
        return sub[0]
    if tgt.endswith("s"):
        stem = tgt[:-1]
        grp = [n for n in names if stem in n]
        return grp or None
    w = tgt.split("_")
    col, kind = (w[0], w[-1]) if w[0] in PAL else (None, w[-1])
    cand = [n for n in names if kind in n] or (names if w[0] in ("big", "large", "small") else [])
    if w[0] in ("big", "large", "small") and len(cand) >= 2:  # size word: the largest / smallest tracked body
        rs = sorted(cand, key=lambda n: inputs[n]["r"])
        if inputs[rs[-1]]["r"] < 1.15 * inputs[rs[0]]["r"]:
            return None
        return rs[0] if w[0] == "small" else rs[-1]
    if col is None or len(cand) < 2:
        return cand[0] if len(cand) == 1 else None
    import av
    import oracle_sprites as OS
    fr = {}
    with av.open(str(BM / e["source_video"])) as c:
        for k, f in enumerate(c.decode(video=0)):
            fr[k] = f.to_ndarray(format="rgb24")
            if k >= 40:
                break
    score = {}
    for n in cand:
        a = st[n]["area"]
        ts = [t for t in range(min(len(a), 40)) if a[t] > 0]
        if not ts:
            continue
        img = fr[ts[0]]
        m = OS.full(st[n]["mask"][ts[0]], img.shape[1], img.shape[0]).astype(bool)
        if m.sum() < 20:
            continue
        rgb = img[m].reshape(-1, 3).mean(0) / 255.0
        score[n] = float(np.linalg.norm(rgb - np.array(PAL[col])))
    if not score:
        return None
    s = sorted(score.items(), key=lambda x: x[1])
    if len(s) > 1 and s[1][1] - s[0][1] < 0.05:  # not clearly one object
        return None
    return s[0][0]


def zone_of(case, pred):
    import tracks as TR
    t_e, T = case["t_e"], case["T"]
    dev = []
    for n, v in case["inputs"].items():
        if n == TR.INS or n not in pred:
            continue
        s, p = TR.fill(v["uv"])[:T], pred[n][:T]
        d = np.where(np.isnan(p[:, 0]) & ~np.isnan(s[:, 0]), 1e9, np.linalg.norm(np.nan_to_num(p - s), axis=1))
        d[:t_e] = 0
        dev.append((n, d))
    hit = [int(np.argmax(d > DEV)) for _, d in dev if (d > DEV).any()]
    if not hit:
        return None, None, []
    td = min(hit)
    movers = [n for n, d in dev if (d > DEV).any()]
    pts = []
    for n in movers:
        r = 1.5 * case["inputs"][n]["r"] + 8
        for uv in (pred[n][td:T], TR.fill(case["inputs"][n]["uv"])[td:T]):
            ok = ~np.isnan(uv[:, 0])
            if ok.any():
                pts.append(np.concatenate([uv[ok] - r, uv[ok] + r]))
    q = np.concatenate(pts) / 2.0  # 1280 -> 640
    x0, y0 = np.clip(q[:, 0].min(), 0, 640), np.clip(q[:, 1].min(), 0, 360)
    x1, y1 = np.clip(q[:, 0].max(), 0, 640), np.clip(q[:, 1].max(), 0, 360)
    px, py = max(24, int(0.1 * (x1 - x0))), max(24, int(0.1 * (y1 - y0)))
    box = [int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(640, x1 + px)), int(min(360, y1 + py))]
    return td, box, movers


def predict():
    import track_physics2d as PH
    import tracks as TR
    (O / "pred").mkdir(parents=True, exist_ok=True)
    (O / "zones").mkdir(exist_ok=True)
    rows, zinfo = {}, {}
    only = sys.argv[2:]
    for i, e in manifest().items():
        if only and i not in only:
            continue
        case, why = load(e)
        if case is None:
            rows[i] = {"kind": e["edit_kind"], "skip": why}
            print(i, "SKIP", why, flush=True)
            continue
        pred = PH.predict(case["inputs"], case["t_e"], case["T"])
        np.savez_compressed(O / "pred" / f"{i}.npz", **{k: v for k, v in pred.items()})
        r = {"kind": e["edit_kind"], "prop": e.get("property"), "t_e": case["t_e"]}
        if case.get("gt"):
            noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
            te_p, te_0 = TR.track_error(pred, case), TR.track_error(noedit, case)
            r.update(err_px=round(te_p * 1280, 1), err_noedit_px=round(te_0 * 1280, 1),
                     track_pes=round(max(-1.0, 1 - te_p / max(te_0, 1e-9)), 3) if te_0 == te_0 and te_p == te_p else None)
        td, box, movers = zone_of(case, pred)
        z = np.zeros((96, 360, 640), bool)
        if box:
            z[:, box[1]:box[3], box[0]:box[2]] = True
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(z.reshape(-1)))
        zinfo[i] = {"box": box, "t_e_pred": td if td is not None else case["t_e"], "movers": movers,
                    "frac": round(float(z[0].mean()), 3), "kind": e["edit_kind"]}
        rows[i] = r
        print(i, r, zinfo[i], flush=True)
    if only:
        return
    json.dump(rows, open(O / "track.json", "w"), indent=1)
    json.dump(zinfo, open(O / "zones.json", "w"), indent=1)
    for k in ("DELETE", "SET"):
        v = [r["track_pes"] for r in rows.values() if r.get("kind") == k and r.get("track_pes") is not None]
        print(k, "n", len(v), "track-PES mean", round(float(np.mean(v)), 3) if v else None,
              "skipped", sum(1 for r in rows.values() if r.get("kind") == k and "skip" in r), flush=True)


def proxy(shard=0, nsh=1):
    import eval_pcve_paste as E
    import r30_inputs as R30
    import r55_prep as P5
    import tracks as TR
    zi = json.load(open(O / "zones.json"))
    man = manifest()
    for j, d in enumerate(sorted(PIN.iterdir())):
        if j % nsh != shard:
            continue
        i, e = d.name, man[d.name]
        if not (O / "zones" / f"{i}.npz").exists():  # no path predicted (ADD / unresolved target): empty region, i.e. none.mp4
            np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(np.zeros(96 * 360 * 640, bool)))
        oq, oz = O / "inputs_Q" / i, O / "inputs_QZ" / i
        dst = ER / "predictions/s2_T/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if (oq / "src.mp4").exists() and (oz / "meta.json").exists() and dst.exists():
            continue
        oq.mkdir(parents=True, exist_ok=True)
        oz.mkdir(parents=True, exist_ok=True)
        if i in zi:
            case, _ = load(e, video=True)
            pz = np.load(O / "pred" / f"{i}.npz")
            vid = TR.render(case, {k: pz[k] for k in pz.files})
        else:  # ADD / no target: the proxy is the source (T = no edit; Q injects the source)
            vid = E.read(BM / e["source_video"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        E.write(dst, vid)
        small = P5.small(vid)
        assert len(small) == 96, (i, len(small))
        R30.write(oq / "src.mp4", small)
        for f in ("none.mp4", "prompt.txt", "meta.json"):
            if not (oq / f).exists():
                os.symlink(os.path.realpath(d / f), oq / f)
        for f in ("none.mp4", "prompt.txt"):
            if not (oz / f).exists():
                os.symlink(os.path.realpath(d / f), oz / f)
        if not (oz / "src.mp4").exists():
            os.symlink(os.path.realpath(oq / "src.mp4"), oz / "src.mp4")
        meta = json.load(open(d / "meta.json"))
        if i in zi:
            meta["t_e"] = int(zi[i]["t_e_pred"])
        meta["arm"] = "r60 QZ (predicted divergence)"
        json.dump(meta, open(oz / "meta.json", "w"))
        print("proxy", i, flush=True)


def root(arm):
    import av
    from PIL import Image
    n = 0
    for i, e in manifest().items():
        p = O / f"h3_{arm}" / f"{i}__f1_s42.npz"
        dst = ER / f"predictions/s2_{arm}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if not p.exists():
            continue
        n += 1
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        g = np.load(p)["gen"]
        with av.open(str(dst), "w") as c:
            st = c.add_stream("libx264", rate=24)
            st.width, st.height, st.pix_fmt = 1280, 720, "yuv420p"
            st.options = {"crf": "18"}
            for f in g[:96]:
                for pk in st.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                    c.mux(pk)
            for pk in st.encode():
                c.mux(pk)
    print(arm, "videos", n, flush=True)


def pes(b):
    out = {}
    f = ER / "predictions" / b / "metrics.csv"
    if not f.exists():
        return out
    for r in csv.DictReader(open(f)):
        if r.get("pes") not in (None, ""):
            out[r["global_id"]] = (float(r["pes"]), r["edit_kind"])
    return out


def summary():
    rng = np.random.default_rng(55)
    arms = ("no_edit", "s2_PZ", "s2_G85", "s2_T", "s2_Q85", "s2_QZ85")
    d = {b: pes(b) for b in arms}
    res = {}
    for b, v in d.items():
        st = {}
        for k in ("ADD", "DELETE", "SET", "all"):
            xs = [x[0] for x in v.values() if k == "all" or x[1] == k]
            if xs:
                st[k] = {"n": len(xs), "pes": round(float(np.mean(xs)), 3), "copy~": sum(abs(x) < 0.05 for x in xs),
                         "better": sum(x >= 0.05 for x in xs), "worse": sum(x <= -0.05 for x in xs)}
        res[b] = st
        print(b, st, flush=True)
    for a, ref in [("s2_QZ85", "no_edit"), ("s2_QZ85", "s2_PZ"), ("s2_QZ85", "s2_T"), ("s2_Q85", "s2_QZ85"),
                   ("s2_G85", "s2_Q85"), ("s2_T", "no_edit"), ("s2_Q85", "no_edit")]:
        for k in ("SET", "DELETE", "all"):
            ids = sorted(i for i in set(d[a]) & set(d[ref]) if k == "all" or d[ref][i][1] == k)
            if not ids:
                continue
            g = np.array([d[a][i][0] - d[ref][i][0] for i in ids])
            bs = g[rng.integers(0, len(g), (10000, len(g)))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res[f"{a}_minus_{ref}_{k}"] = {"n": len(ids), "mean": round(float(g.mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}
            print(f"{a} - {ref} [{k}]", res[f"{a}_minus_{ref}_{k}"], flush=True)
    tr = json.load(open(O / "track.json"))
    for k in ("DELETE", "SET"):
        v = [r["track_pes"] for r in tr.values() if r.get("kind") == k and r.get("track_pes") is not None]
        res[f"track_pes_{k}"] = round(float(np.mean(v)), 3) if v else None
    for pr in ("mass", "friction", "restitution", "initial_velocity"):
        ids = {i.replace("__", "/", 1) for i, r in tr.items() if r.get("prop") == pr}
        v = [r["track_pes"] for r in tr.values() if r.get("prop") == pr and r.get("track_pes") is not None]
        res[f"track_pes_{pr}"] = {"n": len(v), "mean": round(float(np.mean(v)), 3) if v else None}
        for b in ("s2_T", "s2_Q85", "s2_QZ85", "no_edit"):
            xs = [x[0] for gid, x in d[b].items() if gid in ids]
            res[f"{b}_{pr}"] = round(float(np.mean(xs)), 3) if xs else None
    print({k: v for k, v in res.items() if k.startswith("track_pes") or k.endswith(("mass", "friction", "restitution", "velocity"))}, flush=True)
    json.dump(res, open(O / "s60.json", "w"), indent=1)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "proxy":
        proxy(*(int(x) for x in sys.argv[2:4])) if len(sys.argv) > 2 else proxy()
    elif c == "root":
        root(sys.argv[2])
    else:
        {"predict": predict, "summary": summary}[c]()
