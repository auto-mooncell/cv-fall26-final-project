"""Round 122: per-clip seconds from existing logs (shared GPUs, so upper bounds; no exclusive timing)."""
import re, glob, json, statistics as S
from pathlib import Path
R = Path("/path/to/project/runs")
def grab(files, pat):
    out = []
    for f in files:
        for ln in open(f, errors="replace"):
            m = re.search(pat, ln)
            if m: out.append(float(m.group(1)))
    return out
src = {
 "H3 render (our method, region)": ([*glob.glob(str(R / "r120/render_h3*.log"))], r"pinned \d+ (\d+) s\s*$"),
 "MiniMax-Remover": ([str(R / "r120/base_minimax.log")], r"minimax \(.*\) (\d+) s\s*$"),
 "ROSE": ([str(R / "r120/base_rose.log")], r"rose \(.*\) .* (\d+) s\s*$"),
 "VOID (pass 1)": ([str(R / "r125/infer.log")], r"^done \S+ \d+ ([\d.]+) s"),
 "EffectErase": (glob.glob(str(R / "r69/rm/pool_rm_EE/ovl/*.log")), r"(\d+(?:\.\d+)?) s\s*$"),
 "Kiwi-Edit": (glob.glob(str(R / "r51/pool_kiwi/ovl/*.log")), r"(\d+(?:\.\d+)?) s\s*$"),
}
res = {}
for k, (fs, pat) in src.items():
    v = [x for x in grab(fs, pat) if 1 < x < 5000]
    if v:
        q = S.quantiles(v, n=4) if len(v) > 3 else [min(v), S.median(v), max(v)]
        res[k] = {"n": len(v), "median_s": round(S.median(v), 1), "iqr": [round(q[0], 1), round(q[2], 1)]}
    else:
        res[k] = {"n": 0}
    print(k, res[k])
json.dump(res, open(R / "r122_runtime.json", "w"), indent=1)
