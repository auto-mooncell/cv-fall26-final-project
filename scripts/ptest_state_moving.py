"""Round 23 B6: state pairs on MOVING-camera Perception Test clips. Same recipe as ptest_state_pairs.py, in stabilised coordinates:
H[k] maps frame k to the camera of t_e (ORB + RANSAC, direct to the reference frame). plate / end state / zone / state region are
computed on the stabilised clip, on pixels valid in every frame. Stored: filmed frames (JPEG), H, plate (stabilised), zone, state.
Kept only if the camera really moves (median corner motion >= MIN_MOVE px over the clip) and H is reliable.
Usage: ptest_state_moving.py OUT_DIR SHARD NSH  -> OUT_DIR/pair_*.npz, OUT_DIR/screen_SHARD.jsonl"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import ptest_state_pairs as P  # noqa: E402
import state_score as SC  # noqa: E402

W, H, T, TE = P.W, P.H, P.T, P.TE
MIN_MOVE, MAX_MOVE, MIN_INL = 6.0, 90.0, 40
CORNERS = np.float32([[0, 0], [W, 0], [W, H], [0, H]]).reshape(-1, 1, 2)
orb = cv2.ORB_create(1500)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def homs(F):
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in F]
    k0, d0 = orb.detectAndCompute(g[TE], None)
    if d0 is None:
        return None
    out = np.zeros((T, 3, 3), np.float32)
    for t in range(T):
        if t == TE:
            out[t] = np.eye(3)
            continue
        k1, d1 = orb.detectAndCompute(g[t], None)
        if d1 is None:
            return None
        m = bf.match(d1, d0)
        if len(m) < MIN_INL:
            return None
        src = np.float32([k1[x.queryIdx].pt for x in m])
        dst = np.float32([k0[x.trainIdx].pt for x in m])
        Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        if Hm is None or inl.sum() < MIN_INL:
            return None
        out[t] = Hm
    return out


def warp_all(V, Hs, flags=cv2.INTER_LINEAR):
    return np.stack([cv2.warpPerspective(v, h, (W, H), flags=flags) for v, h in zip(V, Hs)])


def build(F, Hs, e1, box):
    mv = np.array([np.linalg.norm(cv2.perspectiveTransform(CORNERS, Hs[t]) - CORNERS, axis=2).mean() for t in range(T)])
    st = {"move_px": float(mv.max())}
    if not (MIN_MOVE <= mv.max() <= MAX_MOVE):
        return None, st
    Fs = warp_all(F, Hs)
    val = warp_all(np.full((T, H, W), 255, np.uint8), Hs, cv2.INTER_NEAREST).min(0) > 0
    st["valid"] = float(val.mean())
    Pl = np.median(Fs[: TE + 1], axis=0).astype(np.float32)
    Q = np.median(Fs[-6:], axis=0).astype(np.float32)
    settled = np.abs(Fs[-6:].astype(np.float32) - Q).max(-1).max(0) <= P.THR
    state = P.clean((np.abs(Q - Pl).max(-1) > P.THR) & settled & val & box)
    st["state_px"] = int(state.sum())
    st["contrast"] = float(np.abs(Q - Pl).mean(-1)[state].mean()) if state.any() else 0.0
    moved = (np.abs(Fs[TE: min(e1 + 3, T)].astype(np.float32) - Pl).max(-1) > P.THR).any(0) & val
    z = P.clean(moved | state)
    z = cv2.dilate(z.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P.K_ZONE, P.K_ZONE))).astype(bool)
    st["zone_frac"] = float(z.mean())
    ok = st["state_px"] >= P.MIN_STATE and st["zone_frac"] <= P.MAX_ZONE and st["contrast"] >= 35 and st["valid"] >= 0.5
    return ((np.clip(Pl + 0.5, 0, 255).astype(np.uint8), np.clip(Q + 0.5, 0, 255).astype(np.uint8), z, state) if ok else None), st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("shard", type=int)
    ap.add_argument("nsh", type=int)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ann = {}
    for fn, d in (("train_annotations/all_train.json", "train_videos/videos"), ("valid_annotations/all_valid.json", "valid_videos/videos")):
        for v, x in json.load(open(P.PT / fn)).items():
            p = P.PT / d / f"{v}.mp4"
            if p.exists() and x["metadata"].get("is_camera_moving"):
                ann[v] = (x, p)
    log = open(a.out / f"screen_{a.shard}.jsonl", "a")
    for v in sorted(ann)[a.shard:: a.nsh]:
        x, p = ann[v]
        m = x["metadata"]
        if m["resolution"][1] < m["resolution"][0]:
            continue
        fps = float(m["frame_rate"])
        acs = [ac for ac in x["action_localisation"] if ac["label"] in P.CLASSES]
        if not acs:
            continue
        try:
            V = P.decode_12fps(p, fps)
        except Exception as e:  # noqa: BLE001
            print(v, e, flush=True)
            continue
        names = {o["id"]: o["label"] for o in x["object_tracking"]}
        for ac in acs:
            lab = ac["label"]
            f0, f1 = ac["frame_ids"]
            s0 = int(round(f0 / fps * P.FPS)) - TE
            e1 = int(round(f1 / fps * P.FPS)) - s0
            if s0 < 0 or e1 > 40 or s0 + T > len(V):
                continue
            F = V[s0: s0 + T]
            Hs = homs(F)
            name = f"pair_{v}_{ac['id']:03d}"
            row = {"pair": name, "video": v, "label": lab, "cls": P.CLASSES[lab], "e1": e1, "keep": False}
            if Hs is not None:
                obj = [o for o in x["object_tracking"] if o["id"] in ac["parent_objects"]]
                res, st = build(F, Hs, e1, P.box_mask(obj, f0) if obj else np.ones((H, W), bool))
                row.update(st)
                row["keep"] = res is not None
                if res is not None:
                    Pl, Q, z, state = res
                    objs = [names[i] for i in ac["parent_objects"] if i in names]
                    row["objs"] = objs
                    row["prompt"] = P.prompt_of(lab, objs)
                    buf, off = SC.enc_video(F)
                    enc = lambda im: cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 98])[1]
                    np.savez(a.out / f"{name}.npz", tgt=buf, off=off, plate=enc(Pl), endst=enc(Q), H=Hs, t_e=np.int32(TE), insert_mask=state, zone=z,
                             meta=np.frombuffer(json.dumps({"kind": "ptest_state_moving", **row}).encode(), np.uint8))
            log.write(json.dumps(row) + chr(10))
            log.flush()
    print("shard", a.shard, "done", flush=True)


if __name__ == "__main__":
    main()
