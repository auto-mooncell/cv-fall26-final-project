"""Round 55c: the selective channel on PCVE-RigidBench (oracle region). Arm PZ = round 55b's P (source pinned up to the
oracle divergence frame) + region pinning: after the divergence, tokens OUTSIDE a static box are pinned to the source
(none.mp4, lossless) and tokens inside it are generated. The box (oracle, from the ground truth): the union over frames
>= t_e_P of the pixels where the edited case's GT video differs from the source case's video (max |RGB| > 25 at
640x360, opened 3x3), as one bounding box per clip padded by 10 % of its size (min 24 px). A box, not the mask, so the
zone does not trace the GT path.
  zones    -> runs/r55c/zones/<id>.npz (zone: packed bool 96 x 360 x 640), runs/r55c/zones.json (box, fraction)
  root     -> runs/r55/eval_root/predictions/s2_PZ/videos/<scene>/<case_id>.mp4 from runs/r55c/h3_PZ
  summary  -> runs/r55c/s2c.json: PZ by kind; copy~ / better / worse counts (|PES| < 0.05); paired gains (bootstrap
              10000, rng 55) of PZ over s2_B, s2_P and no_edit, overall and on SET
Run with cosmos25 + cv."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
BM = R / "data/benchmarks/PCVE-RigidBench-full"
ER = R / "runs/r55/eval_root"
O = R / "runs/r55c"
S2 = R / "runs/r55b/s2"


def read(p, n=96, size=(640, 360)):
    import av
    from PIL import Image
    out = []
    with av.open(str(p)) as c:
        for f in c.decode(video=0):
            out.append(np.asarray(f.to_image().resize(size, Image.BILINEAR)))
            if len(out) == n:
                break
    while len(out) < n:
        out.append(out[-1])
    return np.stack(out)


def zones():
    import cv2
    m = json.load(open(BM / "benchmark_manifest.json"))
    div = json.load(open(S2 / "divergence.json"))
    (O / "zones").mkdir(parents=True, exist_ok=True)
    info = {}
    for e in m["edits"]:
        i = f"{e['scene']}__{e['case_id']}"
        if i not in div or (O / "zones" / f"{i}.npz").exists():
            continue
        te = div[i]["t_e_P"]
        g = read(BM / "scenes" / e["scene"] / "cases" / e["case_id"] / "video.mp4").astype(np.int16)
        s = read(BM / "scenes" / e["scene"] / "cases" / e["source_case_id"] / "video.mp4").astype(np.int16)
        d = (np.abs(g - s).max(-1) > 25)[te:].any(0).astype(np.uint8)
        d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        z = np.zeros((96, 360, 640), bool)
        box = None
        ys, xs = np.nonzero(d)
        if len(xs):
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            px, py = max(24, int(0.1 * (x1 - x0))), max(24, int(0.1 * (y1 - y0)))
            box = [max(0, x0 - px), max(0, y0 - py), min(640, x1 + px), min(360, y1 + py)]
            z[:, box[1]:box[3], box[0]:box[2]] = True
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(z.reshape(-1)))
        info[i] = {"box": [int(v) for v in box] if box else None, "frac": round(float(z[0].mean()), 3), "t_e_P": te,
                   "kind": div[i]["kind"]}
        print(i, info[i], flush=True)
    old = json.load(open(O / "zones.json")) if (O / "zones.json").exists() else {}
    old.update(info)
    json.dump(old, open(O / "zones.json", "w"), indent=1)
    fr = [v["frac"] for v in old.values()]
    print("zones", len(old), "median frac", np.median(fr), "empty", sum(v["box"] is None for v in old.values()), flush=True)


def root():
    import av
    from PIL import Image
    m = json.load(open(BM / "benchmark_manifest.json"))
    n = 0
    for e in m["edits"]:
        i = f"{e['scene']}__{e['case_id']}"
        p = O / "h3_PZ" / f"{i}__f1_s42.npz"
        dst = ER / "predictions/s2_PZ/videos" / e["scene"] / f"{e['case_id']}.mp4"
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
    print("PZ videos", n, flush=True)


def pes(b):
    out = {}
    for r in csv.DictReader(open(ER / "predictions" / b / "metrics.csv")):
        if r.get("pes") not in (None, ""):
            out[r["global_id"]] = (float(r["pes"]), r["edit_kind"])
    return out


def summary():
    rng = np.random.default_rng(55)
    d = {b: pes(b) for b in ("no_edit", "s2_B", "s2_P", "s2_I", "s2_PZ")}
    res = {}
    for b, v in d.items():
        st = {}
        for k in ("ADD", "DELETE", "SET", "all"):
            xs = [x[0] for x in v.values() if k == "all" or x[1] == k]
            st[k] = {"n": len(xs), "pes": round(float(np.mean(xs)), 3), "copy~": sum(abs(x) < 0.05 for x in xs),
                     "better": sum(x >= 0.05 for x in xs), "worse": sum(x <= -0.05 for x in xs)}
        res[b] = st
        print(b, st, flush=True)
    for ref in ("s2_B", "s2_P", "no_edit"):
        for k in ("all", "SET"):
            ids = sorted(i for i in set(d["s2_PZ"]) & set(d[ref]) if k == "all" or d[ref][i][1] == k)
            g = np.array([d["s2_PZ"][i][0] - d[ref][i][0] for i in ids])
            bs = g[rng.integers(0, len(g), (10000, len(g)))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res[f"PZ_minus_{ref}_{k}"] = {"n": len(ids), "mean": round(float(g.mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}
            print(f"PZ - {ref} [{k}]", res[f"PZ_minus_{ref}_{k}"], flush=True)
    json.dump(res, open(O / "s2c.json", "w"), indent=1)


if __name__ == "__main__":
    {"zones": zones, "root": root, "summary": summary}[sys.argv[1]]()
