"""Round 58e unblinding: labels58E.txt + blind58E/key.json -> per-arm lenient / strict over the 10 addcam videos, the
retest agreement of K and A with round 58's first labels, and the pre-registered rule (outside PSNR >= 19.4 dB from
fid58e.json, strict >= 5, lenient >= 5). Writes runs/r58/labels58E_unblind.json."""
import json
from pathlib import Path

R = Path("/path/to/project/runs/r58")
its = json.load(open(R / "items.json"))
vids = [v for v in sorted(its) if its[v]["sub"] == "addcam"]
key = json.load(open(R / "blind58E/key.json"))
first = json.load(open(R / "labels58_unblind.json"))["labels"]
fid = json.load(open(R / "fid58e.json"))
lab = {}
for ln in open(R / "labels58E.txt"):
    if ln.startswith("#") or not ln.strip():
        continue
    n, row, l = ln.split()[:3]
    v = vids[int(n)]
    lab[(v, key[v][int(row) - 1])] = l
arms = key[vids[0]]
tot = {}
for a in arms:
    ls = [lab[(v, a)] for v in vids]
    post = sum(fid[v][a]["post"] for v in vids) / len(vids)
    ok = post >= 19.4 and ls.count("c") >= 5 and sum(l in "cs" for l in ls) >= 5
    tot[a] = {"lenient": sum(l in "cs" for l in ls), "strict": ls.count("c"), "post_psnr": round(post, 2), "passes": ok,
              "labels": dict(zip(vids, ls))}
    print(f"{a:4s} lenient {tot[a]['lenient']:2d} strict {tot[a]['strict']:2d} post {post:6.2f} pass {ok}", "".join(ls))
c58 = json.load(open(R / "labels58C_unblind.json"))["totals"]
agree = {a: sum(lab[(v, a)] == c58[a]["labels"][v] for v in vids) for a in ("K", "A", "S", "D30")}
print("retest agreement with the 58b/c/d labels (of 10)", agree)
json.dump({"totals": tot, "retest_agreement": agree}, open(R / "labels58E_unblind.json", "w"), indent=1)
