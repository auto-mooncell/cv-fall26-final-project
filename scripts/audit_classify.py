"""Revised outcome classes from the audit_sim features. Usage: classify.py SIM_JSON [SIM_JSON ...] [--v2 heldout_dir]"""
import json
import sys
from collections import Counter, defaultdict
import statistics as st


def cls(r):
    if r.get("cls") in ("error", "unclear") or r.get("max_dev_r") is None:
        return r.get("cls", "unclear")
    if r["max_dev_r"] <= 2.0:
        return "pass"
    if r["chain_dev_r"] > 1.0:
        return "chain"
    if r.get("turn_deg") is not None and r["turn_deg"] <= 20 and r["end_sep_r"] <= 4 and r["v_end"] >= 0.5 * r["v_pre"]:
        return "pass"
    if (not r["leave"]) and r["v_end"] <= max(0.25 * r["v_pre"], 1.0) and r["end_dist_obs_r"] <= 6 and r["end_sep_r"] > 2:
        return "stop"
    return "deflect"


def scen(p):
    s = p[5:].rsplit("_", 1)[0]
    return s


v2dir = sys.argv[sys.argv.index("--v2") + 1] if "--v2" in sys.argv else None
args = [a for a in sys.argv[1:] if not a.startswith("--") and a != v2dir]
allrows = {}
for fn in args:
    rows = json.load(open(fn))
    for r in rows:
        r["c"] = cls(r)
        r["rest"] = r.get("v_end") is not None and r["v_end"] <= 1.0 and not r.get("leave")
    allrows[fn] = rows
    n = len(rows)
    c = Counter(r["c"] for r in rows)
    print("%-32s n=%4d  " % (fn, n) + "  ".join("%s %3d (%2d%%)" % (k, c[k], 100 * c[k] / n) for k in ("stop", "deflect", "pass", "chain", "unclear", "error") if c[k]),
          " rest-at-end %2d%%" % (100 * sum(r["rest"] for r in rows) / n),
          " leave %2d%%" % (100 * sum(bool(r.get("leave")) for r in rows) / n))
    by = defaultdict(list)
    for r in rows:
        by[scen(r["pair"])].append(r["c"])
    for s, cs in sorted(by.items()):
        cc = Counter(cs)
        print("   %-34s n=%3d  " % (s, len(cs)) + "  ".join("%s %2d%%" % (k, 100 * cc[k] / len(cs)) for k in ("stop", "deflect", "pass", "chain") if cc[k]))
if v2dir:
    sim = {r["pair"]: r["c"] for rows in allrows.values() for r in rows}
    vis = {r["pair"] for r in json.load(open(f"{v2dir}/physics.json")) if not r["miss"] and r.get("D_none", 0) >= 5}
    print("\nheld-out v2 by target outcome class (visible pairs):")
    arms = ["base_insert", "e0", "e5", "e9c1000", "e9c2000", "e9_2000", "e8", "null_freeze", "null_source", "null_vanish"]
    data = {a: {r["pair"]: r["rel_mover"] for r in json.load(open(f"{v2dir}/{a}.json")) if r["pair"] in vis and r.get("rel_mover") is not None} for a in arms}
    classes = ["stop", "deflect", "pass", "chain"]
    print("%-12s" % "arm" + "".join("%12s" % c for c in classes))
    for a in arms:
        line = "%-12s" % a
        for c in classes:
            v = [data[a][p] for p in data[a] if sim.get(p) == c]
            line += "%7s %+.3f" % ("n=%d" % len(v), st.mean(v)) if v else "%12s" % "-"
        print(line)
