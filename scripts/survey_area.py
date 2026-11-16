"""For every SET / DELETE case: tracks whose `area` is 0 in frames where the mask is present (tracker 3 %-of-frame rule),
with mask size as fraction of frame and centroid motion over those frames (uv frozen vs mask moving)."""
import sys, json, numpy as np
sys.path.insert(0, "scripts")
import r95, r104
out = {}
for kind in ["SET", "DELETE"]:
    for i in r104.ids(kind):
        try:
            case, tgt = r95.load_case(i, kind)
        except Exception as e:
            print("ERR", i, e); continue
        if case is None:
            continue
        st = case["src_raw"]
        T = min(96, case["T"])
        for n in st:
            a = np.asarray(st[n]["area"][:T])
            m = np.asarray(st[n]["mask"][:T])
            px = m.reshape(T, -1).sum(1)
            frac = px / m[0].size
            bad = (a <= 0) & (px > 0)
            if bad.sum() == 0:
                continue
            cy = [np.nonzero(m[t])[0].mean() if px[t] else np.nan for t in range(T)]
            cx = [np.nonzero(m[t])[1].mean() if px[t] else np.nan for t in range(T)]
            c = np.array([cx, cy]).T
            sc = 1280 / m.shape[2]
            mv = np.nanmax(np.linalg.norm(c[bad] - c[bad][0], axis=1)) * sc if bad.any() else 0
            key = f"{kind}:{i}:{n}"
            out[key] = dict(bad=int(bad.sum()), T=T, frac_med=float(np.median(frac[px > 0])), move_px=float(mv), tgt=n == tgt)
            print(key, out[key], flush=True)
json.dump(out, open("runs/r106/area_survey.json", "w"), indent=1)
print("n", len(out))
