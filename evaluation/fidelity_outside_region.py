"""Round 121 (pre-registered): fidelity outside the edit region and temporal stability, on existing outputs.
Per edit one mask for every method: outside = NOT the round-82 / 120 region, frames >= t_e, at 360 x 640.
  psnr   : PSNR to the source over outside pixels (all frames >= t_e pooled)
  lpips  : LPIPS (AlexNet, spatial) to the source, averaged over outside pixels, every 4th frame >= t_e
  warp   : mean |out_t - warp(out_{t-1})| outside, warped with the SOURCE's Farneback flow (t-1 -> t), minus the source's
           own value (0 = as stable as the source; > 0 = flicker / drift the source does not have)
Sets: r120 (manifest.json, seed 42 rows + Z seeds), r82 (27 edits: Z, bernini, kiwi, rose, L).
-> runs/r121/<set>.json (per method: per-item values, mean, bootstrap 95 % CI over edits).
Usage (GPU, sgr_vdn_h3 venv has torch + lpips?): python r121.py r120|r82"""
import os
import json
import sys
from pathlib import Path

import numpy as np

R = Path(os.environ["PROJECT_ROOT"])
OUT = R / "runs/r121"


def unpack_zone(p, T):
    return np.unpackbits(np.load(p)["zone"])[: T * 360 * 640].reshape(T, 360, 640).astype(bool)


def small(a):
    import cv2
    return np.stack([cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) for f in a])


def flows(src):
    import cv2
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in src]
    return [None] + [cv2.calcOpticalFlowFarneback(g[t - 1], g[t], None, 0.5, 3, 15, 3, 5, 1.2, 0) for t in range(1, len(g))]


def warp_err(v, fl, out_m, t_e):
    import cv2
    H, W = v.shape[1:3]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    e = []
    for t in range(max(t_e + 1, 1), len(v)):
        f = fl[t]
        # backward warp of frame t-1 into t: sample t-1 at x - flow(t-1 -> t) (first-order)
        w = cv2.remap(v[t - 1], gx - f[..., 0], gy - f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d = np.abs(v[t].astype(np.float32) - w.astype(np.float32)).mean(-1)
        m = out_m[t]
        if m.any():
            e.append(float(d[m].mean()))
    return float(np.mean(e)) if e else float("nan")


def score(src, gen, zone, t_e, lp, dev):
    import torch
    out_m = ~zone
    out_m[:t_e] = False
    diff = (gen.astype(np.float32) - src.astype(np.float32)) ** 2
    mse = float(diff.mean(-1)[out_m].mean())
    psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-6))
    ks = list(range(t_e, len(src), 4))
    ls = []
    with torch.no_grad():
        for k0 in range(0, len(ks), 8):
            kk = ks[k0:k0 + 8]
            a = torch.from_numpy(src[kk]).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(dev)
            b = torch.from_numpy(gen[kk]).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(dev)
            mp = lp(a, b).squeeze(1).cpu().numpy()  # (n, 360, 640) with spatial=True
            for j, k in enumerate(kk):
                if out_m[k].any():
                    ls.append(float(mp[j][out_m[k]].mean()))
    return psnr, float(np.mean(ls)) if ls else float("nan"), out_m


def boot(x, n=2000, seed=0):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if not len(x):
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def jobs_r120():
    man = json.load(open(R / "runs/r120/manifest.json"))
    route = json.load(open(R / "runs/r120/route.json"))
    S69 = R / "runs/r69/rm"
    for it, x in sorted(route.items()):
        meths = {f"{a}_s42": man[a]["42"][it] for a in ("Z", "Zr", "S", "I", "G", "MM", "EE", "K", "ROSE")}
        meths.update({f"Z_s{s}": man["Z"][s][it] for s in ("2", "3")})
        yield it, x["route"], S69 / "edit" / it / "src.npy", R / "runs/r120/zones" / f"{it}.npz", x["t_e"], meths


def jobs_r82():
    route = json.load(open(R / "runs/r82/route.json"))
    for key, x in sorted(route.items()):
        r, it = key.split("_", 1)
        zp = R / "runs/r82" / f"zones_{r}" / f"{it}.npz"
        if not zp.exists():  # copy- / remover-routed edits have no region; skipped (no common mask)
            continue
        t_e = int(json.load(open(R / "runs" / r / "inputs_L" / it / "meta.json"))["t_e"])
        meths = {"Z_s42": R / "runs/r82/Z" / f"{key}__s42.npz", "L_s42": R / "runs" / r / "h3_L" / f"{it}__f3_s42.npz",
                 "bernini_s42": R / "runs/r51/bernini" / f"{key}__s42.npz", "kiwi_s42": R / "runs/r51/kiwi" / f"{key}__s42.npz"}
        if x["kind"] == "remove":
            meths["rose_s42"] = R / "runs/r51/rose" / f"{key}__s42.npz"
        yield key, x["route"], R / "runs" / r / "edit" / it / "src.npy", zp, t_e, meths


def main(which):
    import lpips
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lp = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(dev).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for it, how, srcp, zp, t_e, meths in {"r120": jobs_r120, "r82": jobs_r82}[which]():
        src = small(np.load(srcp))
        zone = unpack_zone(zp, len(src))
        fl = flows(src)
        out_full = ~zone
        out_full[:t_e] = False
        w_src = warp_err(src, fl, out_full, t_e)
        for m, p in meths.items():
            if p is None or not Path(p).exists():
                continue
            g = np.load(p)["gen"]
            if g.shape != src.shape:
                print("shape", it, m, g.shape, flush=True)
                continue
            ps, lv, om = score(src, g, zone, t_e, lp, dev)
            res.setdefault(m, {})[it] = {"psnr": round(ps, 3), "lpips": round(lv, 4),
                                         "warp": round(warp_err(g, fl, om, t_e) - w_src, 4), "route": how}
        print(it, {m: res[m][it] for m in res if it in res[m]}, flush=True)
    summ = {m: {k: boot([v[k] for v in d.values()]) for k in ("psnr", "lpips", "warp")} | {"n": len(d)} for m, d in res.items()}
    json.dump({"summary": summ, "items": res}, open(OUT / f"{which}.json", "w"), indent=1)
    for m, s in summ.items():
        print(m, s, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
