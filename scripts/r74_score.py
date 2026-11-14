"""Round 74 scoring (pre-registered): routed counts (hit -> L, null -> MiniMax) under both raters.
  r69: set R (64 removals), labels runs/r69/rm/labels69R_*.txt (rater 1) and labels69Rr2_*.txt (rater 2)
  r51: rounds 49/50/50b's 12 removal edits x 3 seeds; L labels from r49/r50/r50b, MiniMax from r57 (rater 1 = the
       original labels in runs/r69/judge/clips/*.json, rater 2 = runs/r69/judge/raw_r2)
-> runs/r74/score.json. Usage: python r74_score.py"""
import glob
import json
import math
from pathlib import Path

R = Path("/path/to/project")
LEN = lambda l: l in ("c", "s")  # noqa: E731


def r69():
    route = {k: v for k, v in json.load(open(R / "runs/r74/route_r69.json")).items() if k != "_summary"}
    key = json.load(open(R / "runs/r69/rm/blind_key.json"))
    its = json.load(open(R / "runs/r69/rm/items.json"))
    out = {}
    for name, pat in (("rater1", "labels69R_*.txt"), ("rater2", "labels69Rr2_*.txt")):
        lab = {}
        for f in glob.glob(str(R / "runs/r69/rm" / pat)):
            for ln in open(f):
                t = ln.split()
                if ln.startswith("#") or len(t) < 3:
                    continue
                lab[(t[0], key[t[0]][t[1]])] = t[2]
        res = {}
        for g in ("all", "hit", "null"):
            ks = [k for k in key if g == "all" or its[k]["side"] == g]
            res[g] = {"n": len(ks), "routed": sum(LEN(lab[(k, route[k]["route"])]) for k in ks),
                      **{a: sum(LEN(lab[(k, a)]) for k in ks) for a in ("L", "MM", "EE", "K")},
                      "oracle": sum(LEN(lab[(k, "L" if its[k]["side"] == "hit" else "MM")]) for k in ks)}
        best = max(res["all"][a] for a in ("MM", "EE", "K"))
        res["pass(routed>=MM+8)"] = res["all"]["routed"] >= res["all"]["MM"] + math.ceil(0.11 * 64)
        res["routed_minus_best_baseline"] = res["all"]["routed"] - best
        out[name] = res
    s = json.load(open(R / "runs/r74/route_r69.json"))["_summary"]
    out["routing"] = s
    out["misrouted"] = [(k, v["side"], v["route"], v["min_iou"], v["max_frac"]) for k, v in route.items()
                        if v["hit"] != (v["side"] == "hit")]
    return out


def r51():
    route = {k: v for k, v in json.load(open(R / "runs/r74/route_r51.json")).items() if k != "_summary"}
    clips = {st: json.load(open(R / f"runs/r69/judge/clips/{st}.json")) for st in ("r49", "r50", "r50b", "r57")}
    r2 = {}
    for st, cs in clips.items():
        for c in cs:
            p = R / "runs/r69/judge/raw_r2/g" / st / f"{c['id']}.json"
            if p.exists():
                r2[(st, c["id"])] = json.load(open(p))["label"]
    out = {}
    for name in ("rater1", "rater2"):
        L, M, routed, oracle, n = 0, 0, 0, 0, 0
        for rid, v in route.items():
            rnd, it = rid.split("_", 1)
            seeds = {}
            for c in clips[rnd]:
                if c["item"] == it and c["arm"] == "L" and c["human"]:
                    lab = c["human"] if name == "rater1" else r2.get((rnd, c["id"]))
                    seeds.setdefault(c["id"], {})["L"] = lab
            Ls = [lab for c in clips[rnd] if c["item"] == it and c["arm"] == "L" and c["human"]
                  for lab in [c["human"] if name == "rater1" else r2.get((rnd, c["id"]))]]
            Ms = [lab for c in clips["r57"] if c["item"] == rid and c["arm"] == "minimax" and c["human"]
                  for lab in [c["human"] if name == "rater1" else r2.get(("r57", c["id"]))]]
            n += len(Ls)
            L += sum(map(LEN, Ls))
            M += sum(map(LEN, Ms))
            routed += sum(map(LEN, Ls if v["route"] == "L" else Ms))
            oracle += sum(map(LEN, Ls if v["side"] == "hit" else Ms))
        out[name] = {"n": n, "L": L, "MM": M, "routed": routed, "oracle": oracle}
    out["routing"] = json.load(open(R / "runs/r74/route_r51.json"))["_summary"]
    return out


if __name__ == "__main__":
    res = {"r69": r69(), "r51": r51()}
    json.dump(res, open(R / "runs/r74/score.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
