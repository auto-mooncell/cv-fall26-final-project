"""Round 69 sets R and A (pre-registered rules), under the blind labels and under the judge (v1 run g and v2 run g).
  R: labels runs/r69/rm/labels69R_*.txt ('<item> <letter> <lab>'), key runs/r69/rm/blind_key.json (item -> letter -> arm)
     rule per baseline X in MM, EE, K: L >= X + ceil(0.11 n) over all edits and L >= X + ceil(0.11 n_hit) over hits
  A: labels runs/r69/add/labels69A.txt ('NN row lab'), key runs/r69/add/blind69A/key.json (vid -> [arm per row])
     rule CF >= K + ceil(0.13 n) lenient; strict and old/new split reported; test-retest on the 30 round-58f videos
-> runs/r69/newscore.json, printed. Usage: python r69_newscore.py"""
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

R = Path("/path/to/project")
J = R / "runs/r69/judge"
LEN = {"c": 1, "s": 1, "w": 0}
STR = {"c": 1, "s": 0, "w": 0}


def kappa(pairs, f=None):
    if f:
        pairs = [(f[a], f[b]) for a, b in pairs]
    n = len(pairs)
    if not n:
        return float("nan")
    cats = sorted({x for p in pairs for x in p})
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else (1.0 if po == 1 else float("nan"))


def judge(st, cid, raw):
    p = J / raw / "g" / st / f"{cid}.json"
    return json.load(open(p))["label"] if p.exists() else None


def set_r():
    items = {k: v for k, v in json.load(open(R / "runs/r69/rm/items.json")).items() if not v.get("dropped")}
    key = json.load(open(R / "runs/r69/rm/blind_key.json"))
    def rd(pat):
        out = {}
        for f in sorted(glob.glob(str(R / "runs/r69/rm" / pat))):
            for ln in open(f):
                t = ln.split("#")[0].split()
                if ln.startswith("#") or len(t) < 3:
                    continue
                out[(t[0], t[1])] = t[2]
        return out
    hum, hum2 = rd("labels69R_*.txt"), rd("labels69Rr2_*.txt")
    raters = {"human": hum, "rater2": hum2,
              "judge_v1": {(it, L): judge("r69R", f"{it}__{L}", "raw") for it in key for L in key[it]},
              "judge_v2": {(it, L): judge("r69R", f"{it}__{L}", "raw_v2") for it in key for L in key[it]}}
    out = {"n_items": len(key)}
    for name, lab in raters.items():
        cnt = defaultdict(lambda: defaultdict(int))
        for (it, L), l in lab.items():
            if l is None or it not in items:
                continue
            a, side = key[it][L], items[it]["side"]
            src = it.split("_")[0]
            for g in ("all", side, f"src:{src}"):
                cnt[g][a + "_len"] += LEN[l]
                cnt[g][a + "_str"] += STR[l]
                cnt[g][a + "_n"] += 1
        n = sum(1 for it in key if it in items)
        nh = sum(1 for it in key if it in items and items[it]["side"] == "hit")
        rule = {}
        for x in ("MM", "EE", "K"):
            a, h = cnt["all"], cnt["hit"]
            rule[x] = {"all": f"L {a['L_len']} vs {x} {a[x + '_len']} (need +{math.ceil(0.11 * n)})",
                       "hit": f"L {h['L_len']} vs {x} {h[x + '_len']} (need +{math.ceil(0.11 * nh)})",
                       "pass": a["L_len"] >= a[x + "_len"] + math.ceil(0.11 * n) and
                               h["L_len"] >= h[x + "_len"] + math.ceil(0.11 * nh)}
        out[name] = {"counts": {g: dict(v) for g, v in cnt.items()}, "rule": rule,
                     "null_false_pass": f"{cnt['all']['N_len']}/{cnt['all']['N_n']}", "n_labels": sum(v is not None for v in lab.values())}
    for name in ("rater2", "judge_v1", "judge_v2"):
        ps = [(hum[k], raters[name][k]) for k in hum if raters[name].get(k)]
        out[f"agree_{name}"] = {"n": len(ps), "k3": kappa(ps), "k_len": kappa(ps, LEN), "k_str": kappa(ps, STR),
                                "raw": round(sum(a == b for a, b in ps) / max(1, len(ps)), 3)}
    return out


def set_a():
    key = json.load(open(R / "runs/r69/add/blind69A/key.json"))
    vids = list(key)
    old = set(json.load(open(R / "runs/r58f/items.json")))
    def rd(p):
        out = {}
        if p.exists():
            for ln in open(p):
                t = ln.split("#")[0].split()
                if ln.startswith("#") or len(t) < 3:
                    continue
                out[(vids[int(t[0])], int(t[1]))] = t[2]
        return out
    hum = rd(R / "runs/r69/add/labels69A.txt")
    hum2 = rd(R / "runs/r69/add/labels69A_r2.txt")
    raters = {"human": hum, "rater2": hum2,
              "judge_v1": {(v, r): judge("r69A", f"{v}__{r}", "raw") for v in vids for r in (1, 2, 3)},
              "judge_v2": {(v, r): judge("r69A", f"{v}__{r}", "raw_v2") for v in vids for r in (1, 2, 3)}}
    out = {"n": len(vids)}
    for name, lab in raters.items():
        cnt = defaultdict(lambda: defaultdict(int))
        for (v, r), l in lab.items():
            if l is None:
                continue
            a = key[v][r - 1]
            for g in ("all", "old" if v in old else "new"):
                cnt[g][a + "_len"] += LEN[l]
                cnt[g][a + "_str"] += STR[l]
        a = cnt["all"]
        need = math.ceil(0.13 * len(vids))
        out[name] = {"counts": {g: dict(x) for g, x in cnt.items()},
                     "rule": f"CF {a['CF_len']} vs K {a['K_len']} (need +{need})", "pass": a["CF_len"] >= a["K_len"] + need}
    for name in ("rater2", "judge_v1", "judge_v2"):
        ps = [(hum[k], raters[name][k]) for k in hum if raters[name].get(k)]
        out[f"agree_{name}"] = {"n": len(ps), "k3": kappa(ps), "k_len": kappa(ps, LEN), "k_str": kappa(ps, STR)}
    for name in ("human", "rater2"):
        lab = raters[name]
        out[f"null_false_pass_{name}"] = sum(LEN[l] for (v, r), l in lab.items() if key[v][r - 1] == "N")
    # test-retest on the 30 old videos: CF vs the 58g labels, K vs the 58f labels
    g58 = json.load(open(R / "runs/r58g/labels58G_unblind.json"))
    f58 = json.load(open(R / "runs/r58f/labels58F_unblind.json"))["totals"]
    old_lab = {(v, "CF"): x["CF"] for v, x in g58["items"].items()}
    old_lab.update({(v, "K"): l for v, l in f58["K"]["labels"].items()})
    for name in ("human", "rater2"):
        ps = []
        for (v, r), l in raters[name].items():
            a = key[v][r - 1]
            if (v, a) in old_lab:
                ps.append((old_lab[(v, a)], l))
        out[f"retest_{name}"] = {"n": len(ps), "k3": kappa(ps), "k_len": kappa(ps, LEN),
                                 "raw": round(sum(a == b for a, b in ps) / max(1, len(ps)), 3)}
    return out


def main():
    res = {}
    for name, f in (("R", set_r), ("A", set_a)):
        try:
            res[name] = f()
        except FileNotFoundError as e:
            res[name] = f"not ready: {e}"
    json.dump(res, open(R / "runs/r69/newscore.json", "w"), indent=1)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
