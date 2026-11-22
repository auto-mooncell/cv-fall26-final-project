"""Round 147 fidelity (pre-registered 1ceb1a1, round-121 style): PSNR to the source outside the round-120 region R, frames
from the pinned prefix on, pooled per edit, for Z (round 120, R inactive) and ZR (round 147, R active), seed 42, at
360 x 640; bootstrap 95 % CI over edits of the mean and of ZR - Z. -> runs/r147/fid.json"""
import json, random
from pathlib import Path
import av, cv2
import numpy as np
R = Path("/path/to/project"); RUN = R / "runs"
out = {}
for d in sorted((RUN / "r147/inputs_ZR").iterdir()):
    it = d.name
    with av.open(str(d / "src.mp4")) as c:
        s = np.stack([cv2.resize(x.to_ndarray(format="rgb24"), (640, 360), interpolation=cv2.INTER_AREA) for x in c.decode(video=0)])[:96].astype(np.float32)
    zone = np.unpackbits(np.load(RUN / "r120/zones" / f"{it}.npz")["zone"])[:96 * 360 * 640].reshape(96, 360, 640).astype(bool)
    rec = {}
    for a, f in (("Z", RUN / "r120/h3_Z" / f"{it}__f3_s42.npz"), ("ZR", RUN / "r147/h3_ZR" / f"{it}__f3_s42.npz")):
        z = np.load(f); g = z["gen"][:96].astype(np.float32); hold = int(z["pinned_frames"])
        T = min(len(g), len(s))
        m = ~zone[:T]; m[:hold] = False
        mse = float(((g[:T] - s[:T]) ** 2)[m].mean()) if m.any() else float("nan")
        rec[a] = 10 * np.log10(255.0 ** 2 / max(mse, 1e-6))
    out[it] = rec
    print(it, {k: round(v, 2) for k, v in rec.items()}, flush=True)
ids = [i for i in out if np.isfinite(out[i]["Z"]) and np.isfinite(out[i]["ZR"])]
rng = random.Random(0)
def ci(f):
    bs = sorted(np.mean([f(rng.choice(ids)) for _ in ids]) for _ in range(10000)); return round(bs[249], 2), round(bs[9749], 2)
summ = {"n": len(ids), "Z": round(float(np.mean([out[i]["Z"] for i in ids])), 2), "ZR": round(float(np.mean([out[i]["ZR"] for i in ids])), 2),
        "ZR_minus_Z": round(float(np.mean([out[i]["ZR"] - out[i]["Z"] for i in ids])), 2), "ci_diff": ci(lambda i: out[i]["ZR"] - out[i]["Z"])}
print(summ)
json.dump({"per_edit": out, "summary": summ}, open(RUN / "r147/fid.json", "w"), indent=1)
