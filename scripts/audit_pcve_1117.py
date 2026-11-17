"""11-17 PCVE low-level audit: per SET (S110 inputs) and DELETE (D110) case:
manifest applies_from_frame vs the input's t_e; frame counts / fps of source, E, output, GT; mean |E - src| and
|output - src| before the edit frame (should be ~0); mean |output - GT| before the edit frame (both are the unedited
scene there); a resolution / shift check (output vs src correlation)."""
import json, csv
from pathlib import Path
import numpy as np, av
R = Path("/path/to/project"); E = R / "runs/r55/eval_root"
man = {f"{e['scene']}/{e['case_id']}": e for e in json.load(open(R / "data/benchmarks/PCVE-RigidBench-full/benchmark_manifest.json"))["edits"]}


def rd(p, n=None):
    with av.open(str(p)) as c:
        st = c.streams.video[0]; fps = float(st.average_rate or 0)
        fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    return np.stack(fr), fps


def small(a):
    import cv2
    return np.stack([cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA) for f in a]).astype(np.float32)


def pes(arm):
    out = {}
    for r in csv.DictReader(open(E / "predictions" / f"s2_{arm}" / "metrics.csv")):
        try: out[f"{r['scene']}/{r.get('case_id') or r.get('case')}"] = float(r["pes"])
        except Exception: pass
    return out


rows = []
for kind, ind, arm in (("SET", "inputs_SET_110", "S110"), ("DELETE", "inputs_DELETE_110", "D110_s42")):
    P = pes(arm)
    for d in sorted((R / "runs/r104" / ind).iterdir()):
        sc, case = d.name.split("__")
        k = f"{sc}/{case}"; e = man[k]
        meta = json.load(open(d / "meta.json"))
        af = int(e.get("applies_from_frame") or 0)
        src, fs = rd(d / "src.mp4"); ef, fe = rd(d / "e_full.mp4")
        out, fo = rd(E / "predictions" / f"s2_{arm}" / "videos" / sc / f"{case}.mp4")
        gt, fg = rd(E / "scenes" / sc / "cases" / case / "video.mp4")
        S, EE, O, G = small(src), small(ef), small(out), small(gt)
        pre = max(1, min(af, len(S), len(EE), len(O), len(G)))
        row = {"kind": kind, "case": k, "pes": round(P.get(k, float("nan")), 2), "timing": e.get("timing"), "applies": af, "t_e": meta.get("t_e"),
               "n": [len(src), len(ef), len(out), len(gt)], "fps": [round(fs, 1), round(fe, 1), round(fo, 1), round(fg, 1)],
               "E-src_pre": round(float(np.abs(EE[:pre] - S[:pre]).mean()), 1),
               "out-src_pre": round(float(np.abs(O[:pre] - S[:pre]).mean()), 1),
               "out-gt_pre": round(float(np.abs(O[:pre] - G[:pre]).mean()), 1),
               "src-gt0": round(float(np.abs(S[0] - G[0]).mean()), 1),
               "out-src_all": round(float(np.abs(O[:min(len(O), len(S))] - S[:min(len(O), len(S))]).mean()), 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
json.dump(rows, open(R / "runs/audit_1117.json", "w"), indent=0)
