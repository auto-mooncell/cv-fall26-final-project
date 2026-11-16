"""Round 74 (pre-registered in RESEARCH.md): hit / null router from source tracks, no VLM.
For a removal item: m_t = the removed object's SAM 2.1 mask (round-51 tracker, frame-11 box prompt), 640x360;
  A  IoU(m_t, m_11) < 0.6 in >= 3 consecutive frames t >= 12           (the object itself changes / is covered)
  B  moving pixels (max_RGB |src_t - src_{t-2}| > 25) cover >= 5 % of D = m_11 dilated by 0.15 sqrt(area_11) px,
     in >= 3 consecutive frames t >= 12                                  (something reaches it)
  hit = A or B -> route L, else -> MiniMax-Remover. Moving camera: frames and masks are first stabilised into frame-11
  coordinates with the item's homographies (r50_stab.stabilize), pixels outside the frame-11 view ignored.
Usage: python r74_router.py r69 | r51 | r73   -> runs/r74/route_<set>.json (decisions + A/B statistics), printed."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
W, H = 640, 360
IOU_T, MOV_T, FRAC_T, RUN, DIL = 0.6, 25, 0.05, 3, 0.15


def read(p):
    import av
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def unpack(m):
    return np.unpackbits(m, axis=1)[:, :W * H].reshape(len(m), H, W).astype(bool)


def runlen(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def route(src, masks, Hm=None):
    """src: (T, 544, 960, 3) uint8; masks: (T, 360, 640) bool; Hm: per-frame 11 -> k homographies (960x544) or None"""
    T = min(len(src), len(masks))
    ok = np.ones((T, H, W), bool)
    if Hm is not None:
        import r50_stab as ST
        # 11-16 (round 73 Z crash): a frame whose stored homography is singular (all-zero rows) would crash
        # stabilize(); give it the nearest valid frame's homography (identity if none). Items without such
        # frames are unchanged.
        Hm = np.array(Hm[:T], dtype=np.float64)
        bad = [k for k in range(len(Hm)) if not np.isfinite(Hm[k]).all() or abs(np.linalg.det(Hm[k])) < 1e-9]
        good = [k for k in range(len(Hm)) if k not in bad]
        for k in bad:
            Hm[k] = Hm[min(good, key=lambda j: abs(j - k))] if good else np.eye(3)
        if bad:
            print("singular homographies replaced:", len(bad), "frames", bad[:5], flush=True)
        st, okb = ST.stabilize(src[:T], Hm[:T])
        mk = np.stack([cv2.resize(m.astype(np.uint8) * 255, (960, 544), interpolation=cv2.INTER_NEAREST) for m in masks[:T]])
        mst, _ = ST.stabilize(np.repeat(mk[..., None], 3, -1), Hm[:T])
        src = st
        masks = np.stack([cv2.resize(m[..., 0], (W, H), interpolation=cv2.INTER_NEAREST) > 127 for m in mst])
        ok = np.stack([cv2.resize(o.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for o in okb])
    sm = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in src[:T]]).astype(np.int16)
    m11 = masks[11]
    a11 = int(m11.sum())
    if a11 == 0:
        return {"hit": None, "why": "empty frame-11 mask"}
    iou = []
    for t in range(12, T):
        inter, uni = (masks[t] & m11).sum(), (masks[t] | m11).sum()
        iou.append(inter / max(1, uni))
    r = max(1, int(round(DIL * a11 ** 0.5)))
    D = cv2.dilate(m11.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    frac = []
    for t in range(12, T):
        mv = (np.abs(sm[t] - sm[t - 2]).max(-1) > MOV_T) & ok[t] & ok[t - 2]
        d = D & ok[t] & ok[t - 2]
        frac.append(float((mv & d).sum() / max(1, d.sum())))
    A = runlen([x < IOU_T for x in iou]) >= RUN
    B = runlen([x >= FRAC_T for x in frac]) >= RUN
    return {"hit": bool(A or B), "A": bool(A), "B": bool(B), "min_iou": round(float(min(iou)), 3),
            "max_frac": round(float(max(frac)), 3), "area11": a11}


def items_r69():
    its = {k: v for k, v in json.load(open(R / "runs/r69/rm/items.json")).items() if not v.get("dropped")}
    for it, v in its.items():
        yield it, v["side"], R / v["src"] / "src.mp4", R / f"runs/r69/rm/tracks/orig/r69_{it}__s0.npz", None


def items_r51():
    for rnd in ("r49", "r50", "r50b"):
        for it, v in json.load(open(R / "runs" / rnd / "items.json")).items():
            if v["kind"] != "remove":
                continue
            hp = R / "runs" / rnd / "edit" / it / "H.npy"
            yield f"{rnd}_{it}", v["side"], R / v["src"] / "src.mp4", R / f"runs/r51/tracks/orig/{rnd}_{it}__s0.npz", \
                (hp if hp.exists() else None)


def items_r73():
    its = {k: v for k, v in json.load(open(R / "runs/r73/items.json")).items() if not v.get("dropped")}
    for it, v in its.items():
        hp = R / "runs/r73/edit" / it / "H.npy"
        yield it, v["side"], R / v["src"] / "src.mp4", R / f"runs/r73/tracks/orig/r73_{it}__s0.npz", hp


def main():
    st = sys.argv[1]
    out = {}
    for it, side, sp, tp, hp in {"r69": items_r69, "r51": items_r51, "r73": items_r73}[st]():
        src = read(sp)
        masks = unpack(np.load(tp)["removed__mask"])
        res = route(src, masks, np.load(hp) if hp is not None else None)
        res["side"] = side
        res["route"] = "L" if res["hit"] else "MM"
        out[it] = res
        print(it, side, res, flush=True)
    n = len(out)
    acc = sum((v["hit"] is True) == (v["side"] == "hit") for v in out.values())
    out["_summary"] = {"n": n, "accuracy": acc, "pred_hit": sum(v["hit"] is True for k, v in out.items() if k != "_summary"),
                       "A_acc": sum(v.get("A") == (v["side"] == "hit") for k, v in out.items() if k != "_summary"),
                       "B_acc": sum(v.get("B") == (v["side"] == "hit") for k, v in out.items() if k != "_summary")}
    (R / "runs/r74").mkdir(exist_ok=True)
    json.dump(out, open(R / f"runs/r74/route_{st}.json", "w"), indent=1)
    print(out["_summary"])


if __name__ == "__main__":
    main()
