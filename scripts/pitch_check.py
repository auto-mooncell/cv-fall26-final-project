import json, numpy as np
R = "/path/to/project"
for sp in ("dev", "test"):
    rows = json.load(open(f"{R}/runs/trk_eval/e_{sp}.json"))
    P = {}
    for r in rows:
        P.setdefault(r["case"], {})[r["pred"]] = r["pes_trk"]
    out = []
    for c, p in P.items():
        m = json.load(open(f"{R}/data/trk_render/{sp}/{c}/meta.json"))
        if not m.get("static") or "d4_s0+E" not in p:
            continue
        out.append((abs(m["cam"]["pitch"]), p["d4_s0+E"] - p["d4_s0"], p["physics2d"], p["d4_s0"]))
    out = np.array(out)
    print(sp, "static cases", len(out), "pitch range", out[:, 0].min().round(), out[:, 0].max().round())
    for lo, hi in ((0, 40), (40, 55), (55, 70), (70, 91)):
        s = out[(out[:, 0] >= lo) & (out[:, 0] < hi)]
        if len(s):
            print(f"  |pitch| {lo}-{hi} (90 = top-down): n={len(s):3d}  E effect {s[:,1].mean():+.3f}  physics2d {s[:,2].mean():+.3f}  d4 {s[:,3].mean():+.3f}")
    print("  corr(|pitch|, E effect)", np.corrcoef(out[:, 0], out[:, 1])[0, 1].round(3), " corr(|pitch|, physics2d)", np.corrcoef(out[:, 0], out[:, 2])[0, 1].round(3))
