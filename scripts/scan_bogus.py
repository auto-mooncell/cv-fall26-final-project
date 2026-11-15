"""tracks that are not bodies (area zeroed everywhere by the 3 %-of-frame rule) but whose masks still enter the proxy
background removal (r80 'all' ROSE mask, tracks.render clean-plate cover)"""
import json, sys
import numpy as np
R = "/path/to/project"
sys.path.insert(0, R + "/scripts"); sys.path.insert(0, R + "/src")
import oracle_sprites as OS, tracks as TR
man = {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(R + "/data/benchmarks/PCVE-RigidBench-full/benchmark_manifest.json"))["edits"]}
seen, out = {}, {}
for i, e in man.items():
    if e["edit_kind"] not in ("DELETE", "SET"):
        continue
    fs = sorted(OS.CACHE.glob(f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz"), key=lambda f: -len({k.split('__')[0] for k in np.load(f).files}))
    if not fs:
        continue
    f = fs[0]
    if f.name not in seen:
        st = TR.dedupe(OS.tracks(f))
        seen[f.name] = [(n, round(float(b["mask"].mean()), 3)) for n, b in st.items() if not (b["area"] > 0).any() and b["mask"].any()]
    if seen[f.name]:
        out[i] = {"kind": e["edit_kind"], "bogus": seen[f.name]}
json.dump(out, open(R + "/runs/bogus_tracks.json", "w"), indent=1)
from collections import Counter
print("cases with a non-body track in the removal masks:", len(out), Counter(v["kind"] for v in out.values()))
for f, v in seen.items():
    if v:
        print(f, v)
