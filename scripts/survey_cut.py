"""How much of each body's own mask the r104 sprite rule keeps (erode 3, minus every other body dilated 7 px; 15 px
around the delete target), per case: the worst body's median kept fraction over frames where it is visible."""
import os
os.environ.setdefault("CR_MAX_FRAC", "0.12")
import sys, json, numpy as np, cv2
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import r95, r104
k = lambda s: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
out = {}
for kind in ["SET", "DELETE"]:
    for i in r104.ids(kind):
        case, tgt = r95.load_case(i, kind)
        if case is None:
            continue
        st = case["src_raw"]
        T = min(96, case["T"])
        bodies = [n for n in st if n == tgt or (st[n]["area"] > 0).any()]
        M = {n: np.asarray(st[n]["mask"][:T]).astype(np.uint8) for n in bodies}  # 640 x 360 grid: scale kernels by 0.5
        worst = []
        for n in bodies:
            if n == tgt:
                continue
            fr = []
            for q in range(T):
                m = cv2.erode(M[n][q], k(3))
                a0 = int(m.sum())
                if a0 < 15:
                    continue
                for o in bodies:
                    if o != n:
                        m[cv2.dilate(M[o][q], k(9 if o == tgt else 5)) > 0] = 0
                fr.append(m.sum() / a0)
            if fr:
                worst.append((float(np.median(fr)), n))
        if worst:
            w = min(worst)
            out[f"{kind}:{i}"] = {"min_body": w[1], "kept_median": round(w[0], 3)}
bad = {k_: v for k_, v in out.items() if v["kept_median"] < 0.8}
json.dump(out, open("runs/r106/cut_survey.json", "w"), indent=1)
print("cases", len(out), "with a body keeping < 80 % of its mask:", len(bad))
for k_, v in sorted(bad.items(), key=lambda x: x[1]["kept_median"]):
    print(k_, v)
