"""Round 127 (pre-registered 11-16, before any output; improve PSNR / LPIPS): difference-gated source paste.
out = a * src + (1 - a) * gen, a = clip((T2 - d) / (T2 - T1), 0, 1), d = Gaussian-blurred (sigma 2 px) mean |gen - src| over
RGB, per frame at 360 x 640, T1 = 4, T2 = 10 grey levels. The gate uses no region: pixels the generator already reproduced get
the exact source pixels (removing the re-encoding loss); everything it changed by more than 10 levels is kept. Applied to
every seed-42 row of round 120 (our Z and, as a control, every baseline), scored with round 121's code unchanged, plus the
change inside the region (mean |pasted - gen| over region pixels, frames >= t_e) as the outcome-safety check.
-> runs/r127/r120.json"""
import json, sys
from pathlib import Path
import numpy as np
R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r121  # noqa: E402

T1, T2 = 4.0, 10.0


def paste(src, gen):
    import cv2
    s, g = src.astype(np.float32), gen.astype(np.float32)
    out = np.empty_like(g)
    for k in range(len(g)):
        d = cv2.GaussianBlur(np.abs(g[k] - s[k]).mean(-1), (0, 0), 2)
        a = np.clip((T2 - d) / (T2 - T1), 0, 1)[..., None]
        out[k] = a * s[k] + (1 - a) * g[k]
    return out.round().clip(0, 255).astype(np.uint8)


def main():
    import lpips, torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lp = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(dev).eval()
    O = R / "runs/r127"; O.mkdir(parents=True, exist_ok=True)
    res = {}
    for it, how, srcp, zp, t_e, meths in r121.jobs_r120():
        src = r121.small(np.load(srcp))
        zone = r121.unpack_zone(zp, len(src))
        fl = r121.flows(src)
        out_full = ~zone; out_full[:t_e] = False
        w_src = r121.warp_err(src, fl, out_full, t_e)
        ins = zone.copy(); ins[:t_e] = False
        for m, p in meths.items():
            if not m.endswith("_s42") or p is None or not Path(p).exists():
                continue
            g = np.load(p)["gen"]
            if g.shape != src.shape:
                continue
            pg = paste(src, g)
            ps, lv, om = r121.score(src, pg, zone, t_e, lp, dev)
            dch = np.abs(pg.astype(np.float32) - g.astype(np.float32)).mean(-1)
            res.setdefault(m + "+P", {})[it] = {"psnr": round(ps, 3), "lpips": round(lv, 4),
                                                "warp": round(r121.warp_err(pg, fl, om, t_e) - w_src, 4), "route": how,
                                                "in_change": round(float(dch[ins].mean()), 3) if ins.any() else 0.0,
                                                "in_frac_gt2": round(float((dch[ins] > 2).mean()), 4) if ins.any() else 0.0}
        print(it, {m: res[m][it] for m in res if it in res[m] and m.startswith("Z")}, flush=True)
    summ = {m: {k: r121.boot([v[k] for v in d.values()]) for k in ("psnr", "lpips", "warp", "in_change", "in_frac_gt2")} | {"n": len(d)}
            for m, d in res.items()}
    json.dump({"summary": summ, "items": res}, open(O / "r120.json", "w"), indent=1)
    for m, s in summ.items():
        print(m, s, flush=True)


if __name__ == "__main__":
    main()
