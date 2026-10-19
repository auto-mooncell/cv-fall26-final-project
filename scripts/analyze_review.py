"""Decode the blind review answers with the key and run the pre-registered analysis (EXPERIMENTS.md, option 4)."""
import json, math
from pathlib import Path
R = Path("/path/to/project/runs/review_r3")
key = json.loads((R / "key.json").read_text())
ans = json.loads((R / "answers_user.json").read_text())["answers"]
pairs = {p["pair"]: p for p in json.loads((R / "pairs.json").read_text())}
methods = ("none", "physics", "learned")
best = {m: 0 for m in methods}; worst = {m: 0 for m in methods}; rows = []
for pid, a in ans.items():
    k = key[pid]
    b, w = k[a["best"]], k[a["worst"]]
    best[b] += 1; worst[w] += 1
    rows.append({"pair": pid, "intervention": pairs[pid]["intervention"], "best": b, "worst": w, "note": a.get("note", "")})
n = len(rows)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d
print(f"n = {n} pairs (single rater)")
for m in methods:
    lo, hi = wilson(best[m], n); lo2, hi2 = wilson(worst[m], n)
    print(f"{m:8s} best {best[m]:2d} ({best[m]/n:.0%}, 95% CI {lo:.0%}-{hi:.0%})   worst {worst[m]:2d} ({worst[m]/n:.0%}, 95% CI {lo2:.0%}-{hi2:.0%})")
for t in sorted({r["intervention"] for r in rows}):
    sel = [r for r in rows if r["intervention"] == t]
    print(t, len(sel), "best:", {m: sum(r["best"] == m for r in sel) for m in methods}, "worst:", {m: sum(r["worst"] == m for r in sel) for m in methods})
pairwise = {(x, y): sum(1 for r in rows if (r["best"] == x and r["worst"] != x) and r["worst"] == y) for x in methods for y in methods if x != y}
print("best-over-worst pair counts:", {f"{x}>{y}": v for (x, y), v in pairwise.items()})
(R / "analysis_user.json").write_text(json.dumps({"n": n, "best": best, "worst": worst, "rows": rows}, indent=1, ensure_ascii=False))
