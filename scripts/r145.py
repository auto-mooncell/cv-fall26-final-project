"""Rounds 145 (E5) and 143b (E3b), pre-registered d6ffb82.
E5: hit/null routing accuracy on round 73 (held out from the v2 rule), Wilson 95 % CI, hits / nulls, for router v2 (named
mover), round 74 (v1) and round 138 (automatic mover). E3b: per-case bootstrap (10 000) 95 % CI of the PCVE dev / test
half means for the given arms (seeds averaged per case)."""
import csv, json, math, random, sys
from pathlib import Path
R = Path("/path/to/project")
RUN = R / "runs"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def route(ct, v1, it):
    x = ct.get(it)
    if x and x.get("key"):
        return x["d0.3"]["run"] >= 2
    return bool(v1[it]["hit"])


def e5():
    its = json.load(open(RUN / "r73/items.json"))
    v1 = json.load(open(RUN / "r74/route_r73.json"))
    ids = sorted(json.load(open(RUN / "r128/contact_r73.json")))
    out = {}
    for name, f in (("v2 named", lambda it, c=json.load(open(RUN / "r128/contact_r73.json")): route(c, v1, it)),
                    ("v1 round 74", lambda it: bool(v1[it]["hit"])),
                    ("v2 automatic", lambda it, c=json.load(open(RUN / "r138/contact_r73.json")): route(c, v1, it))):
        hit = [it for it in ids if its[it]["side"] == "hit"]; nul = [it for it in ids if its[it]["side"] == "null"]
        kh = sum(f(it) for it in hit); kn = sum(not f(it) for it in nul)
        out[name] = {"all": (kh + kn, len(ids), wilson(kh + kn, len(ids))), "hits": (kh, len(hit), wilson(kh, len(hit))),
                     "nulls": (kn, len(nul), wilson(kn, len(nul)))}
        print("E5", name, out[name])
    return out


def load(arm):
    f = RUN / f"r55/eval_root/predictions/s2_{arm}/metrics.csv"
    if not f.exists():
        return None
    out = {}
    for r in csv.DictReader(open(f)):
        try:
            out[f"{r.get('scene')}/{r.get('case_id') or r.get('case')}"] = float(r["pes"])
        except (KeyError, ValueError, TypeError):
            pass
    return out


def e3b(kind, arms):
    man = {f"{e['scene']}/{e['case_id']}": e["edit_kind"] for e in json.load(open(R / "data/benchmarks/PCVE-RigidBench-full/benchmark_manifest.json"))["edits"]}
    split = json.load(open(RUN / "split_r88.json"))
    res = {}
    for arm in arms:
        cases = {}
        for s in ("_s42", "_s2", "_s3", ""):
            d = load(arm + s)
            if d is None:
                continue
            for k, v in d.items():
                if man.get(k) == kind:
                    cases.setdefault(k, []).append(v)
        res[arm] = {}
        for h in ("dev", "test"):
            xs = [sum(v) / len(v) for k, v in cases.items() if (k.split("/")[0] in split["dev"]) == (h == "dev")]
            rng = random.Random(0)
            bs = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(10000)) if xs else [0]
            res[arm][h] = (round(sum(xs) / max(len(xs), 1), 3), len(xs), round(bs[249], 3), round(bs[9749], 3))
        print("E3b", kind, arm, res[arm])
    return res


if __name__ == "__main__":
    out = {"E5": e5(), "E3b_SET": e3b("SET", ["S110"] + sys.argv[1:2]), "E3b_DELETE": e3b("DELETE", ["D115", "D114"] + sys.argv[2:3])}
    json.dump(out, open(RUN / "r145.json", "w"), indent=1)
