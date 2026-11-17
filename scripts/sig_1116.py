"""Paired significance on existing labels/scores (no new runs). Round 120 (majority labels), round 121, OpenVE official judge, PCVE CIs."""
import json, csv, random, math
from collections import defaultdict
from pathlib import Path
R = Path("/path/to/project")
rng = random.Random(2026)

def binom_two(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)

def signflip(d, it=20000):
    d = [x for x in d]; obs = abs(sum(d)); n = 0
    for _ in range(it):
        if abs(sum(x if rng.random() < .5 else -x for x in d)) >= obs - 1e-12: n += 1
    return (n + 1) / (it + 1)

def boot(xs, it=10000):
    m = []
    for _ in range(it):
        s = [xs[rng.randrange(len(xs))] for _ in xs]; m.append(sum(s) / len(s))
    m.sort(); return m[int(.025 * it)], m[int(.975 * it)]

out = []
# ---- round 120
O = R / "runs/r120"
key = json.load(open(O / "blind_key.json")); route = json.load(open(O / "route.json"))
lab = defaultdict(list)
for r in ("r1", "r2", "r3"):
    for ln in open(O / f"labels_{r}.txt"):
        p, L, v = ln.split(); lab[(p, L)].append(v)
ok = {}  # (arm, seed, item) -> lenient correct
for p, rows in key.items():
    it = p[:-1]
    for L, x in rows.items():
        c = sum(v in "cs" for v in lab[(p, L)]) >= 2
        for a in x["arms"]:
            arm, s = a.rsplit("_s", 1); ok[(arm, s, it)] = c
items = sorted(route)
def pair(a, b, seeds, its):
    bb = cc = 0
    for s in seeds:
        for i in its:
            x, y = ok.get((a, s, i)), ok.get((b, s, i))
            if x is None or y is None: continue
            bb += x and not y; cc += y and not x
    return bb, cc
out.append("== Round 120 (majority, lenient), McNemar exact on discordant pairs")
for b in ("MM", "ROSE", "K", "EE"):
    for name, its in (("all", items), ("hit", [i for i in items if route[i]["side"] == "hit"])):
        x, y = pair("Z", b, ["42"], its)
        out.append(f"  Z vs {b:4s} s42 {name:3s}: Z-only {x}, {b}-only {y}, p = {binom_two(x, y):.2g}")
ren = [i for i in items if route[i]["route"] == "render"]; mm = [i for i in items if route[i]["route"] == "minimax"]
out.append("  ablations (3 seeds; per-item difference in #correct seeds, sign-flip permutation over items):")
for b, its in (("Zr", ren), ("S", ren), ("I", ren), ("G", mm)):
    d = [sum(ok.get(("Z", s, i), 0) for s in ("42", "2", "3")) - sum(ok.get((b, s, i), 0) for s in ("42", "2", "3")) for i in its]
    out.append(f"    Z vs {b:2s}: items {len(its)}, sum diff {sum(d):+d}, p = {signflip(d):.2g}")
# ---- round 121
d121 = json.load(open(R / "runs/r121/r120.json"))["items"]
out.append("== Round 121 PSNR outside the edit, paired by item (bootstrap 95% CI of Z - X, sign-flip p)")
for b in ("MM_s42", "ROSE_s42", "EE_s42", "K_s42", "Zr_s42"):
    ks = [k for k in d121["Z_s42"] if k in d121[b]]
    d = [d121["Z_s42"][k]["psnr"] - d121[b][k]["psnr"] for k in ks]
    lo, hi = boot(d)
    out.append(f"  Z - {b:8s}: {sum(d)/len(d):+.2f} dB [{lo:+.2f}, {hi:+.2f}], p = {signflip(d):.2g}")
# ---- OpenVE official judge (gemini-3-flash), OURS vs K, mean of 3 scores per video
sc = defaultdict(dict)
for ln in open(R / "runs/r99/official_judge/scores_gemini3flash.jsonl"):
    j = json.loads(ln)
    if j.get("scores"): sc[(j["cat"], j["vid"])][j["arm"]] = sum(j["scores"]) / len(j["scores"])
cats = defaultdict(list)
for (c, v), a in sc.items():
    if "OURS" in a and "K" in a: cats[c].append(a["OURS"] - a["K"])
out.append("== OpenVE official judge, OURS - Kiwi per video (mean of the 3 scores), sign-flip p")
alld = []
for c, d in sorted(cats.items()):
    alld += d
    out.append(f"  {c:22s} n {len(d):2d}  diff {sum(d)/len(d):+.2f}  wins {sum(x>0 for x in d)} ties {sum(x==0 for x in d)} losses {sum(x<0 for x in d)}  p = {signflip(d):.2g}")
out.append(f"  ALL n {len(alld)} diff {sum(alld)/len(alld):+.2f} p = {signflip(alld, 20000):.2g}")
# ---- PCVE: bootstrap CI of our mean (per case, seed-mean); VPE per-case scores are not public
man = {f"{e['scene']}/{e['case_id']}": e["edit_kind"] for e in json.load(open(R / "data/benchmarks/PCVE-RigidBench-full/benchmark_manifest.json"))["edits"]}
split = json.load(open(R / "runs/split_r88.json"))
def load(arm):
    f = R / f"runs/r55/eval_root/predictions/s2_{arm}/metrics.csv"; o = {}
    for r in csv.DictReader(open(f)):
        try: o[f"{r['scene']}/{r.get('case_id') or r.get('case')}"] = float(r["pes"])
        except Exception: pass
    return o
out.append("== PCVE, per-case 3-seed means, bootstrap 95% CI over cases (VPE's number is a fixed reference)")
for kind, arms, vpe in (("SET", ["S110", "S110_s2", "S110_s3"], .318), ("DELETE", ["D110_s42", "D110_s2", "D110_s3"], .633)):
    per = defaultdict(list)
    for a in arms:
        for k, v in load(a).items():
            if man.get(k) == kind: per[k].append(v)
    m = {k: sum(v) / len(v) for k, v in per.items()}
    for half in ("all", "dev", "test"):
        xs = [v for k, v in m.items() if half == "all" or (k.split("/")[0] in split["dev"]) == (half == "dev")]
        lo, hi = boot(xs)
        out.append(f"  {kind:6s} {half:4s} n {len(xs):3d} mean {sum(xs)/len(xs):.3f} [{lo:.3f}, {hi:.3f}]  VPE {vpe}")
print("\n".join(out))
json.dump(out, open(R / "runs/sig_1116.json", "w"), indent=0)
