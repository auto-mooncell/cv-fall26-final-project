"""Round 128 step 2: contact features. contact_t = |key_t & dilate(removed_ref_t, r)| > 0, t >= 12, r = DIL * sqrt(area_11),
removed_ref_t = the removed object's frame-t mask (frame 11's if empty). Per item: run = longest run of contact frames,
first = first contact frame, tracked = frames with a key mask. Usage: r128_contact.py SET -> runs/r128/contact_<SET>.json"""
import json, sys
from pathlib import Path
import cv2, numpy as np
R = Path("/path/to/project")
W, H = 640, 360


def unpack(m):
    return np.unpackbits(m, axis=1)[:, :W * H].reshape(len(m), H, W).astype(bool)


def feats(rem, key, dil):
    T = min(len(rem), len(key))
    a11 = int(rem[11].sum())
    r = max(1, int(round(dil * a11 ** 0.5)))
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    c = []
    for t in range(12, T):
        ref = rem[t] if rem[t].any() else rem[11]
        D = cv2.dilate(ref.astype(np.uint8), kk) > 0
        c.append(bool((key[t] & D).any()))
    best = cur = 0
    for v in c:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return {"run": best, "n": int(sum(c)), "first": (12 + c.index(True)) if any(c) else None,
            "tracked": int(key[12:T].any((1, 2)).sum()), "a11": a11}


def main(st):
    base = {"r69": ("runs/r69/rm", "runs/r69/rm/tracks/orig/r69_{}__s0.npz"), "r73": ("runs/r73", "runs/r73/tracks/orig/r73_{}__s0.npz")}[st]
    its = {k: v for k, v in json.load(open(R / base[0] / "items.json")).items() if not v.get("dropped")}
    out = {}
    for it, v in sorted(its.items()):
        rem = unpack(np.load(R / base[1].format(it))["removed__mask"])
        z = np.load(R / f"runs/r128/mover/{st}_{it}.npz")
        if "key__mask" not in z.files:
            out[it] = {"side": v["side"], "key": False}
            continue
        key = unpack(z["key__mask"])
        out[it] = {"side": v["side"], "key": True, **{f"d{d}": feats(rem, key, d) for d in (0.0, 0.15, 0.3)}}
    json.dump(out, open(R / f"runs/r128/contact_{st}.json", "w"), indent=1)
    print("written", st, len(out))


if __name__ == "__main__":
    main(sys.argv[1])
