"""Round 150 (T1, pre-registered e6809a7): round-121 fidelity code unchanged on set R with VOID and Ours-with-R added,
split by the v2 route. -> runs/r150/r120.json (round-121 format) and runs/r150/by_route.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import r121 as F  # noqa: E402
R = F.R; RUN = R / "runs"
F.OUT = RUN / "r150"
ct = json.load(open(RUN / "r128/contact_r69.json")); v1 = json.load(open(RUN / "r74/route_r69.json"))
r120route = json.load(open(RUN / "r120/route.json"))


def v2(it):
    x = ct.get(it)
    return (x["d0.3"]["run"] >= 2) if x and x.get("key") else bool(v1[it]["hit"])


def jobs():
    S69 = RUN / "r69/rm"
    for it in sorted(r120route):
        g = v2(it)
        mm = S69 / "minimax" / f"r69_{it}__s42.npz"
        meths = {"OURS": (RUN / "r120/h3_Z" / f"{it}__f3_s42.npz") if g else mm,
                 "OURS_R": (RUN / "r147/h3_ZR" / f"{it}__f3_s42.npz") if g else mm,
                 "MM": mm, "ROSE": RUN / "r120/rose" / f"r69_{it}__s42.npz", "EE": S69 / "effecterase" / f"r69_{it}__s42.npz",
                 "K": S69 / "kiwi" / f"r69_{it}__s42.npz", "VOID": RUN / "r125/void" / f"r69_{it}__s42.npz"}
        yield it, ("gen" if g else "rem"), S69 / "edit" / it / "src.npy", RUN / "r120/zones" / f"{it}.npz", r120route[it]["t_e"], meths


F.jobs_r120 = jobs
if __name__ == "__main__":
    F.main("r120")
    d = json.load(open(F.OUT / "r120.json"))["items"]
    out = {}
    for m, items in d.items():
        for route in ("gen", "rem"):
            v = [x for x in items.values() if x["route"] == route]
            out.setdefault(m, {})[route] = {k: F.boot([x[k] for x in v]) for k in ("psnr", "lpips", "warp")} | {"n": len(v)}
    json.dump(out, open(F.OUT / "by_route.json", "w"), indent=1)
    for m, x in out.items():
        print(m, {r: (round(y["psnr"][0], 2), round(y["lpips"][0], 4), y["n"]) for r, y in x.items()})
