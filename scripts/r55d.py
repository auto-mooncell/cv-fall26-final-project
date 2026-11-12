"""Round 55d: can the zone channel carry the PATH? Arm G<s> = round 55c's PZ (oracle divergence pin + oracle region pin)
with the zone's tokens started from the GROUND-TRUTH edited video's latents noised to sigma s (r24_h3.run inject; rows
wait at that noise level, then denoise) instead of pure noise. Outside the zone everything is pinned to the source as
in PZ, so the only change from PZ is coarse path information inside the region. s = 0.85 and 0.95 (dose).
  inputs   -> runs/r55d/inputs_G/<id>/{none.mp4, prompt.txt, meta.json} = links to round 55b's inputs_P, src.mp4 = the
              GT edited video at 960x544 (r55_prep.small), so r25 --inject reads the GT
  root A   -> runs/r55/eval_root/predictions/s2_<A>/videos from runs/r55d/h3_<A>
  summary  -> runs/r55d/s2d.json: per-arm PES by kind with copy~ / better / worse; paired bootstrap (10000, rng 55) of each
              G arm minus PZ, P and no_edit, overall and on SET; the 55c motion groups (less / same / more) for PZ and G
Run with cosmos25 + cv."""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
BM = R / "data/benchmarks/PCVE-RigidBench-full"
ER = R / "runs/r55/eval_root"
O = R / "runs/r55d"
PIN = R / "runs/r55b/s2/inputs_P"
ARMS = ("G85", "G95")


def inputs():
    import r30_inputs as R30
    import r55_prep as P5
    m = {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(BM / "benchmark_manifest.json"))["edits"]}
    n = 0
    for d in sorted(PIN.iterdir()):
        o = O / "inputs_G" / d.name
        o.mkdir(parents=True, exist_ok=True)
        for f in ("none.mp4", "prompt.txt", "meta.json"):
            if not (o / f).exists():
                os.symlink(os.path.realpath(d / f), o / f)
        if not (o / "src.mp4").exists():
            g = P5.small(P5.read(BM / m[d.name]["edited_video"]))
            assert len(g) == 96, (d.name, len(g))
            R30.write(o / "src.mp4", g)
        n += 1
    print("inputs_G", n, flush=True)


def root(arm):
    import av
    from PIL import Image
    m = json.load(open(BM / "benchmark_manifest.json"))
    n = 0
    for e in m["edits"]:
        i = f"{e['scene']}__{e['case_id']}"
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
    p = ER / "predictions" / b / "metrics.csv"
    if not p.exists():
        return out
    for r in csv.DictReader(open(p)):
        if r.get("pes") not in (None, ""):
            out[r["global_id"]] = (float(r["pes"]), r["edit_kind"])
    return out


def summary():
    rng = np.random.default_rng(55)
    d = {b: pes(b) for b in ("no_edit", "s2_P", "s2_PZ") + tuple(f"s2_{a}" for a in ARMS)}
    d = {b: v for b, v in d.items() if v}
    res = {}
    for b, v in d.items():
        st = {}
        for k in ("ADD", "DELETE", "SET", "all"):
            xs = [x[0] for x in v.values() if k == "all" or x[1] == k]
            st[k] = {"n": len(xs), "pes": round(float(np.mean(xs)), 3), "copy~": sum(abs(x) < 0.05 for x in xs),
                     "better": sum(x >= 0.05 for x in xs), "worse": sum(x <= -0.05 for x in xs)}
        res[b] = st
        print(b, st, flush=True)
    for a in ARMS:
        if f"s2_{a}" not in d:
            continue
        for ref in ("s2_PZ", "s2_P", "no_edit"):
            for k in ("all", "SET"):
                ids = sorted(i for i in set(d[f"s2_{a}"]) & set(d[ref]) if k == "all" or d[ref][i][1] == k)
                g = np.array([d[f"s2_{a}"][i][0] - d[ref][i][0] for i in ids])
                bs = g[rng.integers(0, len(g), (10000, len(g)))].mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                res[f"{a}_minus_{ref}_{k}"] = {"n": len(ids), "mean": round(float(g.mean()), 3),
                                               "ci95": [round(float(lo), 3), round(float(hi), 3)]}
                print(f"{a} - {ref} [{k}]", res[f"{a}_minus_{ref}_{k}"], flush=True)
    ms = json.load(open(R / "runs/r55c/motion_split.json"))["items"]
    man = {f"{e['scene']}__{e['case_id']}": e["global_id"] for e in json.load(open(BM / "benchmark_manifest.json"))["edits"]}
    grp = {}
    for b in ("s2_PZ",) + tuple(f"s2_{a}" for a in ARMS):
        if b not in d:
            continue
        for gname in ("less", "same", "more"):
            xs = [d[b][man[i]][0] for i, it in ms.items() if it["group"] == gname and man[i] in d[b]]
            grp[f"{b}_{gname}"] = {"n": len(xs), "pes": round(float(np.mean(xs)), 3),
                                   "better": sum(x >= 0.05 for x in xs), "worse": sum(x <= -0.05 for x in xs)}
            print(b, gname, grp[f"{b}_{gname}"], flush=True)
    res["motion_groups"] = grp
    json.dump(res, open(O / "s2d.json", "w"), indent=1)


if __name__ == "__main__":
    {"inputs": inputs, "summary": summary}.get(sys.argv[1], lambda: root(sys.argv[2]))()
