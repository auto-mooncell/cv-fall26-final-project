"""Round 58b/58c unblinding: labels58C.txt + blind58C/key.json -> per-arm lenient / strict over the 10 addcam videos, the
retest agreement of K and A with round 58's first labels, and the pre-registered rule (outside PSNR >= 19.4 dB from
fid58c.json, strict >= 5, lenient >= 5). Writes runs/r58/labels58C_unblind.json."""
import json
from pathlib import Path

R = Path("/path/to/project/runs/r58")
its = json.load(open(R / "items.json"))
vids = [v for v in sorted(its) if its[v]["sub"] == "addcam"]
key = json.load(open(R / "blind58C/key.json"))
first = json.load(open(R / "labels58_unblind.json"))["labels"]
fid = json.load(open(R / "fid58c.json"))
lab = {}
for ln in open(R / "labels58C.txt"):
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
agree = {a: sum(lab[(v, a)] == first[f"{v}|{'ours' if a == 'A' else 'K'}"] for v in vids) for a in ("K", "A")}
print("retest agreement (of 10)", agree)
json.dump({"totals": tot, "retest_agreement": agree}, open(R / "labels58C_unblind.json", "w"), indent=1)
