"""Round 69 judge scoring (pre-registered): agreement of the Qwen3-VL judge (run g) with the blind labels per set and
per family (confusion, raw agreement, kappa 3-class / lenient / strict, item bootstrap CI), the null control, the
judge's self-consistency (g vs t1, t2), per-arm pass rates under both raters, and every pre-registered decision recomputed
with the judge's labels. -> runs/r69/judge/score.json, printed summary. Usage: python r69_score.py [RUN]"""
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

R = Path("/path/to/project")
O = R / "runs/r69/judge"
FAM = {"cons": ["r49", "r50", "r50b", "r51", "r53", "r53b", "r56", "r57", "r59", "r64"],
       "app": ["r52b", "r58", "r58B", "r58C", "r58E", "r58F", "r58G"]}
RUN = sys.argv[1] if len(sys.argv) > 1 else "g"
SUF = "_v2" if __import__("os").environ.get("R69_V2") == "1" else ""
RAWD = __import__("os").environ.get("R69_RAW", "raw" + SUF)   # raw (v1) | raw_v2 | raw_r2 (second blind rater)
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
    return (po - pe) / (1 - pe) if pe < 1 else (1.0 if po == 1 else float("nan"))


def boot(rows, stat, n=2000, seed=69):
    """rows: list of (item, pair); resample items"""
    by = defaultdict(list)
    for it, p in rows:
        by[it].append(p)
    its = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        ps = [p for it in (rng.choice(its) for _ in its) for p in by[it]]
        v = stat(ps)
        if not math.isnan(v):
            vals.append(v)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)] if vals else None


def agree(rows, ci=False):
    ps = [p for _, p in rows]
    out = {"n": len(ps), "raw": round(sum(a == b for a, b in ps) / max(1, len(ps)), 3),
           "k3": round(kappa(ps), 3), "k_len": round(kappa(ps, LEN), 3), "k_str": round(kappa(ps, STR), 3),
           "raw_len": round(sum(LEN[a] == LEN[b] for a, b in ps) / max(1, len(ps)), 3),
           "confusion_h_by_j": {h: {j: sum(1 for a, b in ps if a == h and b == j) for j in "csw"} for h in "csw"}}
    if ci:
        out["k_len_ci"] = boot(rows, lambda q: kappa(q, LEN))
        out["k3_ci"] = boot(rows, kappa)
    return out


def load():
    clips, jl = [], {}
    for p in sorted((O / ("clips" + SUF)).glob("*.json")):
        clips += json.load(open(p))
    for run in ("g", "t1", "t2"):
        for c in clips:
            f = O / RAWD / run / c["set"] / f"{c['id']}.json"
            if f.exists():
                jl[(run, c["set"], c["id"])] = json.load(open(f))["label"]
    return clips, jl


# ------------------------------------------------------------------ decisions
def counts(lab, clips, st, arms, kind=LEN, filt=None, weight=None):
    n = 0
    for c in clips:
        if c["set"] != st or c["arm"] not in arms or (filt and not filt(c)):
            continue
        l = lab.get((st, c["id"]))
        if l is None:
            continue
        n += kind[l] * (weight(c) if weight else 1)
    return n


def side(c):
    return c.get("side_key") or ("hit" if "hit-removal" in c.get("side", "") else "null" if "null-removal" in c.get("side", "")
                                 else "on" if "on-path" in c.get("side", "") else "off" if "off-path" in c.get("side", "") else "")


def decisions(lab, clips):
    D = {}
    rm = lambda c: side(c) in ("hit", "null")  # noqa: E731
    ins = lambda c: side(c) in ("on", "off")  # noqa: E731
    for st in ("r49", "r50", "r50b"):
        L, S = counts(lab, clips, st, {"L"}), counts(lab, clips, st, {"S"})
        D[st] = {"L": L, "S": S, "O": counts(lab, clips, st, {"O"}), "pass(L>=S+4)": L >= S + 4}
    Lall = sum(counts(lab, clips, st, {"L"}) for st in ("r49", "r50", "r50b"))
    Lrm = sum(counts(lab, clips, st, {"L"}, filt=rm) for st in ("r49", "r50", "r50b"))
    Lins = sum(counts(lab, clips, st, {"L"}, filt=ins) for st in ("r49", "r50", "r50b"))
    d = {"L": Lall, "L_rm": Lrm, "L_ins": Lins}
    for x in ("vace", "kiwi"):
        d[x] = counts(lab, clips, "r51", {x})
        d[f"L>={x}+8"] = Lall >= d[x] + 8
    d["copy_ins(x3)"] = counts(lab, clips, "r51", {"copy"}, weight=lambda c: 3)
    d["L_ins>=copy+8"] = Lins >= d["copy_ins(x3)"] + 8
    d["void"] = counts(lab, clips, "r51", {"void"})
    d["L_rm>=void+4"] = Lrm >= d["void"] + 4
    D["r51"] = d
    d = {x: counts(lab, clips, "r52b", {x}) for x in ("K", "A", "B", "M", "A2")}
    d["pass(A2 or M >= K-2)"] = max(d["A2"], d["M"]) >= d["K"] - 2
    D["r52b"] = d
    hit53 = lambda c: c["item"] in ("Q35rm", "Q56rm", "P141rm")  # noqa: E731
    d = {}
    Ll, Ln = counts(lab, clips, "r53", {"L"}), counts(lab, clips, "r53", {"L"}, filt=lambda c: not hit53(c))
    d["L"] = Ll
    for x in ("KR", "EF", "KE"):
        X, Xh, Xn = (counts(lab, clips, "r53", {x}), counts(lab, clips, "r53", {x}, filt=hit53),
                     counts(lab, clips, "r53", {x}, filt=lambda c: not hit53(c)))
        d[x] = {"all": X, "hit": Xh, "null": Xn, "pass": X >= Ll + 4 and Xh >= 6 and Xn >= Ln - 1}
    D["r53"] = d
    d = {x: counts(lab, clips, "r53b", {x}) for x in ("O", "P1", "P2")}
    d["branch"] = "prompt design (P2>=3)" if d["P2"] >= 3 else "text channel fails (P2<=1)" if d["P2"] <= 1 else "between"
    D["r53b"] = d
    L, V = counts(lab, clips, "r56", {"L"}), counts(lab, clips, "r56", {"VOID"})
    D["r56"] = {"L": L, "S": counts(lab, clips, "r56", {"S"}), "VOID": V,
                "branch": "L>=VOID+3 beat" if L >= V + 3 else "L>=VOID-1 extends" if L >= V - 1 else
                "L<=VOID-4 VOID stronger" if L <= V - 4 else "between (VOID-3..VOID-2)"}
    d = {"L": Lall, "L_rm": Lrm}
    for x in ("lucy", "streamedit"):
        d[x] = counts(lab, clips, "r57", {x})
        d[f"L>={x}+8"] = Lall >= d[x] + 8
    d["minimax"] = counts(lab, clips, "r57", {"minimax"})
    d["L_rm>=minimax+4"] = Lrm >= d["minimax"] + 4
    D["r57"] = d
    ours = counts(lab, clips, "r58", {"A", "M"})
    K = counts(lab, clips, "r58", {"K"})
    D["r58"] = {"ours": ours, "K": K, "branch": "ours>=K+4" if ours >= K + 4 else "K>=ours+4" if K >= ours + 4 else "tie"}
    D["r58B"] = {x: [counts(lab, clips, "r58B", {x}), counts(lab, clips, "r58B", {x}, STR)] for x in ("K", "A", "B")}
    d = {}
    for x in ("K", "A", "S", "I", "F90", "I50", "I85", "D30", "D10", "V95"):
        l, s = counts(lab, clips, "r58C", {x}), counts(lab, clips, "r58C", {x}, STR)
        d[x] = {"len": l, "str": s, "pass(str>=5,len>=5)": s >= 5 and l >= 5}
    D["r58C"] = d
    d = {}
    for x in ("K", "A", "C", "PS", "PD", "S", "D30"):
        l, s = counts(lab, clips, "r58E", {x}), counts(lab, clips, "r58E", {x}, STR)
        d[x] = {"len": l, "str": s, "pass": s >= 5 and l >= 5}
    d["PS or PD >= C+2 strict"] = max(d["PS"]["str"], d["PD"]["str"]) >= d["C"]["str"] + 2
    D["r58E"] = d
    d = {x: {"len": counts(lab, clips, "r58F", {x}), "str": counts(lab, clips, "r58F", {x}, STR)} for x in ("K", "C", "PS")}
    d["R1 C or PS >= K+4 len"] = max(d["C"]["len"], d["PS"]["len"]) >= d["K"]["len"] + 4
    d["R2 PS >= C+3 str"] = d["PS"]["str"] >= d["C"]["str"] + 3
    D["r58F"] = d
    key = list(json.load(open(R / "runs/r58g/blind58G/key.json")))
    inter = {key[n] for n in (1, 6, 7, 17, 18, 20, 23, 24, 25, 27)}
    fi, fo = (lambda c: c["item"] in inter), (lambda c: c["item"] not in inter)
    g = {x: {"int_len": counts(lab, clips, "r58G", {x}, filt=fi), "int_str": counts(lab, clips, "r58G", {x}, STR, fi),
             "oth_str": counts(lab, clips, "r58G", {x}, STR, fo)} for x in ("C", "PS", "CF")}
    g["R1"] = g["CF"]["int_str"] >= g["C"]["int_str"] + 2 and g["CF"]["int_len"] >= g["C"]["int_len"]
    g["R2"] = g["CF"]["oth_str"] >= g["C"]["oth_str"] - 1
    g["R3"] = g["R1"] and g["CF"]["int_str"] >= g["PS"]["int_str"] + 2
    D["r58G"] = g
    a, b = counts(lab, clips, "r59", {"L8"}), counts(lab, clips, "r59", {"L50"})
    D["r59"] = {"L8": a, "L50": b, "switch(L8>=L50-3)": a >= b - 3}
    e = counts(lab, clips, "r64", {"effecterase"})
    D["r64"] = {"effecterase": e, "minimax": counts(lab, clips, "r64", {"minimax"}), "threat(EE>=28)": e >= 28,
                "EE_hit": counts(lab, clips, "r64", {"effecterase"}, filt=lambda c: side(c) == "hit")}
    return D


def flips(h, j, path=""):
    out = []
    if isinstance(h, dict):
        for k in h:
            out += flips(h[k], j.get(k) if isinstance(j, dict) else None, f"{path}/{k}")
    elif isinstance(h, (bool, str)) and h != j:
        out.append(f"{path}: human {h} -> judge {j}")
    return out


def main():
    clips, jl = load()
    hum = {(c["set"], c["id"]): c["human"] for c in clips if c["human"]}
    jud = {(c["set"], c["id"]): jl.get((RUN, c["set"], c["id"])) for c in clips}
    res = {"run": RUN, "sets": {}, "families": {}, "null": {}, "self": {}, "arms": {}}
    missing = [k for k, v in jud.items() if v is None]
    res["missing"] = len(missing)
    for fam, sets in FAM.items():
        allrows = []
        for st in sets:
            rows = [(c["item"], (c["human"], jud[(st, c["id"])])) for c in clips
                    if c["set"] == st and c["human"] and jud.get((st, c["id"]))]
            allrows += [((st, it), p) for it, p in rows]
            res["sets"][st] = agree(rows)
            nl = [jud[(st, c["id"])] for c in clips if c["set"] == st and c["arm"] == "NULL" and jud.get((st, c["id"]))]
            res["null"][st] = {"n": len(nl), "false_pass": sum(l in "cs" for l in nl), "c": sum(l == "c" for l in nl)}
        res["families"][fam] = agree(allrows, ci=True)
        nl = [jud[(c["set"], c["id"])] for c in clips if c["set"] in sets and c["arm"] == "NULL" and jud.get((c["set"], c["id"]))]
        res["null"][fam] = {"n": len(nl), "false_pass_rate": round(sum(l in "cs" for l in nl) / max(1, len(nl)), 3),
                            "c_rate": round(sum(l == "c" for l in nl) / max(1, len(nl)), 3)}
        kl = res["families"][fam]["k_len"]
        res["families"][fam]["usable"] = ("second scorer" if kl >= 0.6 and res["null"][fam]["false_pass_rate"] <= 0.10
                                          else "not usable" if kl < 0.4 or res["null"][fam]["false_pass_rate"] > 0.10
                                          else "cross-check")
        for other in ("t1", "t2"):
            ps = [(jud[(c["set"], c["id"])], jl.get((other, c["set"], c["id"]))) for c in clips if c["set"] in sets]
            ps = [p for p in ps if p[0] and p[1]]
            if ps:
                res["self"][f"{fam}_g_vs_{other}"] = {"n": len(ps), "k3": round(kappa(ps), 3), "k_len": round(kappa(ps, LEN), 3)}
    arms = defaultdict(lambda: [0, 0, 0])
    for c in clips:
        if c["human"] and jud.get((c["set"], c["id"])):
            a = arms[f"{c['set']}:{c['arm']}"]
            a[0] += 1
            a[1] += LEN[c["human"]]
            a[2] += LEN[jud[(c["set"], c["id"])]]
    res["arms"] = {k: {"n": v[0], "human_len": v[1], "judge_len": v[2]} for k, v in sorted(arms.items())}
    dh, dj = decisions(hum, clips), decisions({k: v for k, v in jud.items() if v}, clips)
    res["decisions"] = {"human": dh, "judge": dj, "flips": flips(dh, dj)}
    json.dump(res, open(O / f"score_{RAWD}_{RUN}.json", "w"), indent=1)
    print("missing", len(missing))
    for st, a in res["sets"].items():
        print(f"{st:5s} n {a['n']:4d} raw {a['raw']:.2f} k3 {a['k3']:.2f} klen {a['k_len']:.2f} kstr {a['k_str']:.2f} "
              f"null fp {res['null'][st]['false_pass']}/{res['null'][st]['n']}")
    for fam, a in res["families"].items():
        print(fam, {k: a[k] for k in ("n", "raw", "k3", "k3_ci", "k_len", "k_len_ci", "k_str", "usable")}, res["null"][fam])
    print("self", res["self"])
    print("FLIPS", *res["decisions"]["flips"], sep="\n  ")


if __name__ == "__main__":
    main()
