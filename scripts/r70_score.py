"""Round 70 summary (pre-registered rules). Reads the official harness's metrics.csv of every scored arm under
runs/r70/eval_root/predictions, keeps the eligible cases (no_edit case PES defined), averages seeds per case, and writes
runs/r70/s70.json: per arm mean PES (all / O7 / R22 / G16 / O7+R22), better / copy-like / worse counts, and the paired
contrasts of the rules with a case bootstrap and a scene-cluster bootstrap (10000, rng 70). Run with cosmos25."""
import csv
import json
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
ER = R / "runs/r70/eval_root"
O = R / "runs/r70"
ARMS = {"no_edit": ["no_edit"], "C": ["C"], "trk_phys": ["trk_phys"],
        "trk_d4g": ["trk_d4g_s0", "trk_d4g_s1", "trk_d4g_s2"],
        "B": ["B_s42", "B_s2", "B_s3"], "MT": ["MT_s42", "MT_s2", "MT_s3"], "M": ["M_s42", "M_s2", "M_s3"],
        "vace": ["wan_vace_14b"]}
SELF = {"domino_chain/r70add_edit_remove_domino_1", "mahjong_dice/r70add_edit_remove_red_die",
        "pool_collision/r70add_edit_remove_cue_ball"}  # amendment 2: self-launched inserts
CONTRASTS = [("M", "C"), ("M", "no_edit"), ("M", "MT"), ("M", "B"), ("MT", "C"), ("B", "C"), ("trk_d4g", "M"),
             ("trk_phys", "M"), ("trk_d4g", "C"), ("trk_phys", "C")]


def pes(b):
    f = ER / "predictions" / b / "metrics.csv"
    if not f.exists():
        return {}
    out = {}
    for r in csv.DictReader(open(f)):
        if r.get("pes") not in (None, ""):
            out[r["global_id"]] = float(r["pes"])
    return out


def boot(d, ids, scene, rng, n=10000):
    g = np.array([d[i] for i in ids])
    bs = g[rng.integers(0, len(g), (n, len(g)))].mean(1)
    sc = sorted({scene[i] for i in ids})
    by = {s: [d[i] for i in ids if scene[i] == s] for s in sc}
    cl = []
    for _ in range(n):
        pick = rng.integers(0, len(sc), len(sc))
        v = sum((by[sc[k]] for k in pick), [])
        cl.append(np.mean(v))
    q = lambda a: [round(float(x), 3) for x in np.percentile(a, [2.5, 97.5])]  # noqa: E731
    return {"n": len(ids), "mean": round(float(g.mean()), 3), "ci_case": q(bs), "ci_scene": q(cl)}


def main():
    man = {e["global_id"]: e for e in json.load(open(ER / "benchmark_manifest.json"))["edits"]}
    group = {i: e["r70_group"] for i, e in man.items()}
    scene = {i: e["scene"] for i, e in man.items()}
    ex = json.load(open(O / "excluded.json")) if (O / "excluded.json").exists() else {}
    elig = set(pes("no_edit")) - set(ex)
    res = {"eligible": {"n": len(elig), **{g: sum(group[i] == g for i in elig) for g in ("O7", "R22", "G")}},
           "excluded": {i: ex.get(i, "no_edit PES undefined (no PES-eligible mover)") for i in sorted(set(man) - elig)}, "arms": {}, "contrasts": {}}
    per = {}
    for a, runs in ARMS.items():
        got = [pes(b) for b in runs]
        got = [g for g in got if g]
        if not got:
            continue
        ids = sorted(i for i in elig if all(i in g for g in got))
        per[a] = {i: float(np.mean([g[i] for g in got])) for i in ids}
        st = {"seeds": len(got), "n": len(ids)}
        for name, sel in (("all", lambda i: True), ("O7", lambda i: group[i] == "O7"), ("R22", lambda i: group[i] == "R22"),
                          ("G16", lambda i: group[i] == "G"), ("O7+R22", lambda i: group[i] != "G"),
                          ("static", lambda i: i not in SELF)):
            xs = [per[a][i] for i in ids if sel(i)]
            if xs:
                st[name] = {"n": len(xs), "pes": round(float(np.mean(xs)), 3),
                            "better": sum(x >= 0.05 for x in xs), "copy~": sum(abs(x) < 0.05 for x in xs),
                            "worse": sum(x <= -0.05 for x in xs)}
        st["per_seed_all"] = [round(float(np.mean([g[i] for i in ids])), 3) for g in got]
        res["arms"][a] = st
        print(a, json.dumps(st), flush=True)
    rng = np.random.default_rng(70)
    for a, b in CONTRASTS:
        if a not in per or b not in per:
            continue
        ids = sorted(set(per[a]) & set(per[b]))
        d = {i: per[a][i] - per[b][i] for i in ids}
        res["contrasts"][f"{a}-{b}"] = {"all": boot(d, ids, scene, rng),
                                        "O7+R22": boot(d, [i for i in ids if group[i] != "G"], scene, rng),
                                        "static": boot(d, [i for i in ids if i not in SELF], scene, rng)}
        print(f"{a} - {b}", json.dumps(res["contrasts"][f"{a}-{b}"]), flush=True)
    res["per_case"] = {i: {a: round(per[a][i], 3) for a in per if i in per[a]} for i in sorted(elig)}
    json.dump(res, open(O / "s70.json", "w"), indent=1)


if __name__ == "__main__":
    main()
