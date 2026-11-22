"""Round 148 (R1, pre-registered 2c591ba): re-analysis of the round-141 labels (set R, one session, 3 raters, majority).
(a) strict counts + paired sign tests; (b) hits only, McNemar exact on lenient-correct; (c) cluster bootstrap over source
clips (95 % CI of Ours - X, lenient, all and hits); (d) routed-baseline composites (router v2: nulls -> MiniMax, hits ->
VOID or ROSE) vs Ours. -> runs/r148.json"""
import json, random, re
from collections import Counter
from math import comb
from pathlib import Path
R = Path("/path/to/project"); RUN = R / "runs"
key = json.load(open(RUN / "r141/blind/key.json"))
its = json.load(open(RUN / "r69/rm/items.json"))
lab = {}
for r in (1, 2, 3):
    for h in "ab":
        for l in open(RUN / f"r141/labels_r{r}_{h}.txt", encoding="utf8"):
            m = re.match(r"^\s*([A-Z]+\d+(?:rm|null))\s+([A-Z])\b\s+([csw])\b", l)
            if m:
                lab.setdefault(r, {})[(m[1], m[2])] = m[3]


def maj(it, L):
    c = Counter(lab[r][(it, L)] for r in lab).most_common()
    return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else "s"


ARMS = ["OURS", "MM", "ROSE", "EE", "K", "VOID"]
lb = {it: {a: maj(it, next(L for L, x in key[it].items() if a in x["arms"])) for a in ARMS} for it in key}
ct = json.load(open(RUN / "r128/contact_r69.json")); v1 = json.load(open(RUN / "r74/route_r69.json"))


def routed(it):
    x = ct.get(it)
    return (x["d0.3"]["run"] >= 2) if x and x.get("key") else bool(v1[it]["hit"])


for hb in ("VOID", "ROSE"):
    for it in lb:
        lb[it][f"COMP_{hb}"] = lb[it][hb] if routed(it) else lb[it]["MM"]
ARMS2 = ARMS[1:] + ["COMP_VOID", "COMP_ROSE"]
ok = lambda g: g in ("c", "s")  # noqa: E731
side = {it: its[it]["side"] for it in lb}
clip = {it: its[it]["src"] for it in lb}


def sign(b, w):
    return min(1.0, 2 * sum(comb(b + w, i) for i in range(max(b, w), b + w + 1)) / 2 ** (b + w)) if b + w else 1.0


out = {}
ids = sorted(lb); hits = [i for i in ids if side[i] == "hit"]
for a in ["OURS"] + ARMS2:
    out.setdefault("counts", {})[a] = {"lenient": sum(ok(lb[i][a]) for i in ids), "strict": sum(lb[i][a] == "c" for i in ids),
                                       "hits_lenient": sum(ok(lb[i][a]) for i in hits), "hits_strict": sum(lb[i][a] == "c" for i in hits)}
rng = random.Random(0)
clips = sorted(set(clip.values())); byclip = {c: [i for i in ids if clip[i] == c] for c in clips}
for X in ARMS2:
    bs = sum(lb[i]["OURS"] == "c" and lb[i][X] != "c" for i in ids); ws = sum(lb[i]["OURS"] != "c" and lb[i][X] == "c" for i in ids)
    bh = sum(ok(lb[i]["OURS"]) and not ok(lb[i][X]) for i in hits); wh = sum(not ok(lb[i]["OURS"]) and ok(lb[i][X]) for i in hits)
    diffs_all, diffs_hit = [], []
    for _ in range(10000):
        smp = [rng.choice(clips) for _ in clips]
        e = [i for c in smp for i in byclip[c]]
        diffs_all.append(sum(ok(lb[i]["OURS"]) - ok(lb[i][X]) for i in e))
        diffs_hit.append(sum(ok(lb[i]["OURS"]) - ok(lb[i][X]) for i in e if side[i] == "hit"))
    diffs_all.sort(); diffs_hit.sort()
    out.setdefault("tests", {})[X] = {
        "strict_sign": (bs, ws, round(sign(bs, ws), 5)), "hits_mcnemar": (bh, wh, round(sign(bh, wh), 5)),
        "cluster_ci_all": (diffs_all[249], diffs_all[9749]), "cluster_ci_hits": (diffs_hit[249], diffs_hit[9749])}
out["n_clips"] = len(clips)
out["rule_composite_plus5_hits"] = {hb: out["counts"]["OURS"]["hits_lenient"] >= out["counts"][f"COMP_{hb}"]["hits_lenient"] + 5 for hb in ("VOID", "ROSE")}
json.dump(out, open(RUN / "r148.json", "w"), indent=1)
print(json.dumps(out, indent=1))
