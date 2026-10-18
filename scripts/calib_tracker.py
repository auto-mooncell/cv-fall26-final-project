"""Calibrate tracker noise on TRK-Render dev: source tracker tracks vs exact projected GT (1280x720 frame)."""
import glob, json, sys, numpy as np
sys.path.insert(0, "/path/to/project/src")
import oracle_sprites as O
err_rel, miss, gaps, swaps, nobj, bias = [], [], [], 0, 0, []
for d in sorted(glob.glob("/path/to/project/data/trk_render/dev/case_*"))[:150]:
    g = np.load(d + "/gt.npz"); st = O.tracks(d + "/source_tracks.npz")
    for n, tr in st.items():
        i = int(n[3:]); gt = g["src_uv"][i]; r = float(g["r_px"][i])
        vis = tr["area"] > 0; ok = vis & ~np.isnan(gt[:, 0])
        uv = tr["uv"] * 2
        nobj += 1
        miss.append(1 - vis[~np.isnan(gt[:, 0])].mean())
        e = np.linalg.norm(uv[ok] - gt[ok], axis=1)
        err_rel += list(e / max(r, 1))
        e_full = np.linalg.norm(uv - np.nan_to_num(gt), axis=1)
        bias.append(np.mean(uv[ok] - gt[ok], 0) / max(r, 1)) if ok.any() else None
        run = 0
        for v in vis:
            if not v: run += 1
            elif run: gaps.append(run); run = 0
        # identity swap: tracker sits on another object's GT for >= 5 frames
        for j in range(len(g["src_uv"])):
            if j == i: continue
            dj = np.linalg.norm(uv - g["src_uv"][j], axis=1)
            if ((dj < 0.5 * r) & ok & (e_full > 2 * r)).sum() >= 5: swaps += 1; break
er = np.array(err_rel)
print(json.dumps({"objects": nobj, "err_over_r": {"median": float(np.median(er)), "p90": float(np.percentile(er, 90)), "p99": float(np.percentile(er, 99))},
                  "missing_frac_mean": float(np.mean(miss)), "gap_len": {"n": len(gaps), "median": float(np.median(gaps)) if gaps else 0, "p90": float(np.percentile(gaps, 90)) if gaps else 0},
                  "id_swap_frac": swaps / nobj, "bias_over_r_mean": np.mean(bias, 0).tolist(), "bias_over_r_std": np.std(bias, 0).tolist()}, indent=1))
