"""Round 91 diagnostic: the F2 format's ceiling. Per delete, every combination of {unchanged, still, continue} over the
non-target bodies (continue at the VLM-free proximity contact time AND at each VLM-reported frame of runs/r91b/r91c);
best track-PES per case vs the VLM's (r91c) and the predictor's. Uses GT only to compute the ceiling."""
import itertools, json, os, sys
import numpy as np
os.environ["R91_OWNDECAY"] = "1"
R = "/path/to/project"
sys.path.insert(0, R + "/scripts"); sys.path.insert(0, R + "/src")
import r91, tracks as TR
split = json.load(open(R + "/runs/split_r88.json"))
base = json.load(open(R + "/runs/r88/track_bound.json"))
vlm = json.load(open(R + "/runs/r91c/track.json"))
rows = []
for i, (e, case, tgt) in r91.cases().items():
    if not case.get("gt"):
        continue
    names = [n for n in case["inputs"] if n not in (TR.INS, tgt)]
    tcs_opts = [None]
    for run in ("r91b", "r91c"):
        f = f"{R}/runs/{run}/vlm/{i}/answers.json"
        if os.path.exists(f):
            for a in json.load(open(f)):
                d = {}
                b = json.load(open(f"{R}/runs/r91/vlm/{i}/bodies.json"))
                inv = {v: k for k, v in b["labels"].items()}
                for L, how in a.items():
                    if isinstance(how, list) and len(how) > 1 and L in inv:
                        d[inv[L]] = int(how[1])
                if d:
                    tcs_opts.append(d)
    noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
    t0 = TR.track_error(noedit, case)
    best = -9
    for combo in itertools.product(("unchanged", "still", "continue"), repeat=len(names)):
        plan = dict(zip(names, combo))
        for tcs in tcs_opts:
            pred = r91.plan_paths(case, tgt, plan, tcs)
            tp = TR.track_error(pred, case)
            if t0 == t0 and tp == tp:
                best = max(best, max(-1.0, 1 - tp / max(t0, 1e-9)))
    half = "dev" if e["scene"] in split["dev"] else "test"
    rows.append((half, i, best, vlm.get(i, {}).get("tpes"), base.get(i, {}).get("tpes")))
    print(f"{half} ceiling {best:+.2f} vlm {vlm.get(i, {}).get('tpes', float('nan')):+.2f} pred {base.get(i, {}).get('tpes', float('nan')):+.2f} {i}", flush=True)
for h in ("dev", "test"):
    r = [x for x in rows if x[0] == h and x[3] is not None and x[4] is not None]
    print(h, "n", len(r), "ceiling", round(np.mean([x[2] for x in r]), 3), "VLM-F2c", round(np.mean([x[3] for x in r]), 3), "predictor", round(np.mean([x[4] for x in r]), 3))
