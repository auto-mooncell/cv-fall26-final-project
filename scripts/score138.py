"""Round 138 scoring: workflow count (majority, lenient) with the committed labels of round 120 (set R) and round 73,
for router v2 with the named mover (runs/r128) and with the automatic mover (runs/r138). Each item takes the label of the
file its route selects (render: set R h3_Z; r73 h3_Z where round 74 rendered, else h3_L; MiniMax s42 otherwise).
Missing labels are listed. usage: python3 score138.py [named-only]"""
import json, sys
from collections import Counter
from pathlib import Path
R = Path("/path/to/project")
RUN = R / "runs"
SETS = {"r69": ("r120", RUN / "r69/rm/items.json"), "r73": ("r73", RUN / "r73/items.json")}


def labels(lab_dir):
    key = json.load(open(RUN / lab_dir / "blind_key.json"))
    per = {}
    for r in (1, 2, 3):
        for ln in open(RUN / lab_dir / f"labels_r{r}.txt"):
            t = ln.split()
            if len(t) >= 3 and t[2] in ("c", "s", "w") and t[0] in key and t[1] in key[t[0]]:
                f = key[t[0]][t[1]]["file"]
                per.setdefault(f, {}).setdefault(r, []).append(t[2])
    out = {}
    for f, d in per.items():
        votes = [Counter(v).most_common(1)[0][0] for v in d.values()]      # one vote per rater per file
        m = Counter(votes).most_common()
        out[f] = m[0][0] if len(m) == 1 or m[0][1] > m[1][1] else "s"
    return out


def route(ct, v1, it):
    x = ct.get(it)
    if x and x.get("key"):
        return "render" if x["d0.3"]["run"] >= 2 else "mm"
    return "render" if v1[it]["hit"] else "mm"


def files(st, it, v173):
    if st == "r69":
        return str(RUN / "r120/h3_Z" / f"{it}__f3_s42.npz"), str(RUN / "r69/rm/minimax" / f"r69_{it}__s42.npz")
    rd = "h3_Z" if v173[it].get("route") == "L" else "h3_L"
    return str(RUN / "r73" / rd / f"{it}__f3_s42.npz"), str(RUN / "r73/minimax" / f"r73_{it}__s42.npz")


def main():
    named_only = len(sys.argv) > 1
    res = {}
    for st, (ld, itp) in SETS.items():
        lab = labels(ld)
        its = json.load(open(itp))
        ct_n = json.load(open(RUN / f"r128/contact_{st}.json"))
        ct_a = None if named_only else json.load(open(RUN / f"r138/contact_{st}.json"))
        v1 = json.load(open(RUN / f"r74/route_{st}.json"))
        ids = sorted(ct_n)
        out = {"n": len(ids)}
        for name, ct in (("named", ct_n), ("auto", ct_a)):
            if ct is None:
                continue
            ok = hit_ok = acc = 0
            miss = []
            for it in ids:
                rt = route(ct, v1, it)
                fr, fm = files(st, it, v1)
                f = fr if rt == "render" else fm
                side = its[it]["side"]
                acc += (rt == "render") == (side == "hit")
                if f not in lab:
                    miss.append((it, rt))
                    continue
                g = lab[f] in ("c", "s")
                ok += g
                hit_ok += g and side == "hit"
            out[name] = {"workflow": ok, "hits": hit_ok, "routing_acc": acc, "unlabelled": miss}
        mm = sum(lab.get(files(st, it, v1)[1]) in ("c", "s") for it in ids)
        out["minimax"] = mm
        res[st] = out
        print(st, json.dumps(out))
    if not named_only:
        json.dump(res, open(RUN / "r138/score.json", "w"), indent=1)


if __name__ == "__main__":
    main()
