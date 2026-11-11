"""Round 52 score (pre-registered rule): per video and arm, the mean of the three OpenVE rubric scores (cap applied);
paired by video, B vs K and A vs K: mean difference and win-or-tie share. "Ours >= Kiwi" if mean >= K - 0.1 and
win-or-tie >= 50 %. Per category and per dimension too; N (the unedited source) is the judge's null control.
Sheets for my own look: 10 videos drawn with rng 52, rows source / K / A / B at 6 frames -> runs/r52/look_<k>.jpg
(arm order fixed here; the judge's view was one video per call). -> runs/r52/score.json. Usage (cosmos25): r52_score.py"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402

DIMS = ("Instruction Compliance", "Consistency & Detail Fidelity", "Visual Quality & Stability")
ARMS = ("N", "K", "A", "B")


def main():
    J = json.load(open(C.O / "judge.json"))
    its = C.items()
    sc = {}
    for vid, v in its.items():
        for a in ARMS:
            r = J.get(f"{vid}|{a}")
            if r is None:
                continue
            ds = [r.get(d) for d in DIMS]
            sc[(vid, a)] = {"mean": float(np.mean(ds)) if all(x is not None for x in ds) else None,
                            **{d: r.get(d) for d in DIMS}}
    out = {"n_judged": len(J), "missing_or_unparsed": [f"{k[0]}|{k[1]}" for k, v in sc.items() if v["mean"] is None]}
    for cat in (None, "local_add", "local_remove"):
        vids = [vid for vid, v in its.items() if cat is None or v["cat"] == cat]
        key = cat or "all"
        res = {}
        for a in ARMS:
            m = [sc[(vid, a)]["mean"] for vid in vids if (vid, a) in sc and sc[(vid, a)]["mean"] is not None]
            res[a] = {"n": len(m), "mean": round(float(np.mean(m)), 3) if m else None,
                      **{d: round(float(np.mean([sc[(vid, a)][d] for vid in vids if (vid, a) in sc
                                                  and sc[(vid, a)][d] is not None])), 3) for d in DIMS}}
        for a in ("A", "B"):
            pairs = [(sc[(vid, a)]["mean"], sc[(vid, "K")]["mean"]) for vid in vids
                     if (vid, a) in sc and (vid, "K") in sc and sc[(vid, a)]["mean"] is not None
                     and sc[(vid, "K")]["mean"] is not None]
            if not pairs:
                continue
            x, k = np.array(pairs).T
            res[f"{a}_vs_K"] = {"n": len(pairs), "diff": round(float((x - k).mean()), 3),
                                "win_or_tie": round(float((x >= k).mean()), 3), "win": round(float((x > k).mean()), 3),
                                "pass": bool(x.mean() >= k.mean() - 0.1 and (x >= k).mean() >= 0.5)}
        out[key] = res
    json.dump(out, open(C.O / "score.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "missing_or_unparsed"}, indent=1))
    print("missing/unparsed", out["missing_or_unparsed"])
    if len(sys.argv) > 1 and sys.argv[1] == "look":
        rng = np.random.default_rng(52)
        pick = rng.choice(sorted(its), 10, replace=False)
        for j, vid in enumerate(pick):
            ks = np.round(np.linspace(0, C.NF - 1, 6)).astype(int)
            rows = []
            for a in ARMS:
                g = C.src(vid) if a == "N" else np.load(C.O / a / f"{vid}.npz")["gen"]
                t = np.concatenate([np.asarray(Image.fromarray(g[k]).resize((320, 182))) for k in ks], 1)
                im = Image.fromarray(t)
                s = sc.get((vid, a), {}).get("mean")
                ImageDraw.Draw(im).text((4, 4), f"{a} judge {s}", fill=(255, 255, 0))
                rows.append(np.asarray(im))
            im = Image.fromarray(np.concatenate(rows, 0))
            ImageDraw.Draw(im).text((4, 170), f"{vid}: {its[vid]['prompt'][:140]}", fill=(255, 80, 80))
            im.save(C.O / f"look_{j}.jpg", quality=82)
            print("look", j, vid, flush=True)


if __name__ == "__main__":
    main()
