"""Round 23 (direction B): real state-change pairs from Perception Test action segments (CC BY 4.0, static camera).
target = the filmed clip (49 frames, 12 fps, 480x272); the event starts at t_e = 12.
source = the same clip with the affected zone held at the pre-event plate (median of the prefix) after t_e, i.e. the event
does not happen. Prefix and everything outside the zone are identical real pixels, so the construction error stays on the input
side and the target is always filmed.
zone    = H x W bool, dilated union of |frame - plate| > THR over frames >= t_e (the event, hand included).
state   = H x W bool (stored as insert_mask), pixels where the settled end state differs from the plate.
Screening keeps segments whose end state has settled (no hand in the state region over the last frames), with a real
state change and a zone that is not the whole frame. Prompt = the label with the annotated object names.
Usage: ptest_state_pairs.py OUT_DIR SHARD NSH [--save] [--list JSON] -> OUT_DIR/screen_SHARD.jsonl and, with --save, pair_*.npz"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import subprocess
import sys

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import state_score as SC  # noqa: E402
PT = R / "data/ptest/raw"
W, H, T, TE, FPS = 480, 272, 49, 12, 12.0
THR, MIN_STATE, MAX_ZONE, K_ZONE = 25, 200, 0.45, 19
FF = os.environ.get("FFMPEG", "ffmpeg")
CLASSES = {"Opening something": "artic", "Closing something": "artic",
           "Pouring something from something into something": "pour",
           "Tearing something into pieces": "deform", "Breaking something": "deform", "Folding something": "deform",
           "Unfolding something": "deform", "Crumpling something": "deform", "Cutting something with something": "deform",
           "Covering something with something": "place", "Putting something into something": "place",
           "Putting something on top of something": "place", "Taking something out of something": "place",
           "Dropping something on top of something": "place", "Plugging something into something": "place",
           "Unplugging something from something": "place", "Pushing something": "place"}
VERB = {"Opening": "opens", "Closing": "closes", "Turning": "turns", "Pouring": "pours", "Tearing": "tears", "Breaking": "breaks",
        "Folding": "folds", "Unfolding": "unfolds", "Crumpling": "crumples", "Cutting": "cuts", "Covering": "covers",
        "Putting": "puts", "Taking": "takes", "Dropping": "drops", "Plugging": "plugs", "Unplugging": "unplugs", "Pushing": "pushes"}


def prompt_of(label, objs):
    words = label.split()
    words[0] = VERB[words[0]]
    objs = list(objs)
    out = []
    for w in words:
        if w == "something":
            out.append("the " + objs.pop(0) if objs else "something")
        else:
            out.append(w)
    return "A static camera films a table top. A hand " + " ".join(out) + ". The result stays that way until the end of the video; nothing else changes."


def clean(m, k_open=3, k_close=5, min_area=30):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 1
    return keep.astype(bool)


def shift_px(a, b):
    (dx, dy), _ = cv2.phaseCorrelate(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32))
    return float(np.hypot(dx, dy))


def box_mask(objs, f0, pad=10):
    """H x W bool: union of the annotated boxes (normalised x1, y1, x2, y2) of the action's objects from the event on, padded."""
    m = np.zeros((H, W), bool)
    for o in objs:
        fr = [b for f, b in zip(o["frame_ids"], o["bounding_boxes"]) if f0 <= f] or o["bounding_boxes"][-1:]
        for x0, y0, x1, y1 in fr:
            m[max(int(y0 * H) - pad, 0): int(y1 * H) + pad, max(int(x0 * W) - pad, 0): int(x1 * W) + pad] = True
    return m


def build(F, e1, box=None):
    """state = settled pixels that differ from the plate (a hand still moving at the end is not settled, so it is left out);
    zone = the event up to e1 + 2 plus the state; a camera shift between start and end rejects the clip."""
    P = np.median(F[: TE + 1], axis=0).astype(np.float32)
    Q = np.median(F[-6:], axis=0).astype(np.float32)
    settled = np.abs(F[-6:].astype(np.float32) - Q).max(-1).max(0) <= THR
    state = clean((np.abs(Q - P).max(-1) > THR) & settled)
    if box is not None:  # round 23: only the action's objects; a person who moved is not a state change
        state = clean(state & box)
    st = {"state_px": int(state.sum()), "shift": shift_px(F[0], F[-1]), "shift_mid": shift_px(F[0], F[24])}
    st["contrast"] = float(np.abs(Q - P).mean(-1)[state].mean()) if state.any() else 0.0
    end = min(e1 + 3, T)
    moved = (np.abs(F[TE:end].astype(np.float32) - P).max(-1) > THR).any(0)
    z = clean(moved | state)
    z = cv2.dilate(z.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_ZONE, K_ZONE))).astype(bool)
    st["zone_frac"] = float(z.mean())
    st["prefix_motion"] = float(np.mean([(np.abs(F[k].astype(np.float32) - P).max(-1) > THR)[z].mean() for k in range(TE - 2, TE + 1)])) if z.any() else 0.0  # B9 selection, as runs/side/prefix.py
    ok = st["state_px"] >= MIN_STATE and st["zone_frac"] <= MAX_ZONE and st["shift"] <= 1.0 and st["shift_mid"] <= 1.0 and st["contrast"] >= 35
    if not ok:
        return None, st
    S = F.copy()
    plate = np.clip(P + 0.5, 0, 255).astype(np.uint8)
    for t in range(TE, T):
        S[t][z] = plate[z]
    return (S, z, state), st


def decode_12fps(path, fps):
    """Whole video at 12 fps, 480x272, RGB (one decode per video, ffmpeg): list index = round(frame / fps * 12)."""
    cmd = [FF, "-v", "error", "-i", str(path), "-vf", f"fps=12,scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, timeout=300).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("shard", type=int)
    ap.add_argument("nsh", type=int)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--list", type=Path, help="JSON list of pair names to write (others skipped)")
    ap.add_argument("--skip", type=Path, help="directory of earlier screen_*.jsonl: videos listed there are skipped (B9: new videos only)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    want = set(json.loads(a.list.read_text())) if a.list else None
    ann = {}
    for fn, d in (("train_annotations/all_train.json", "train_videos/videos"), ("valid_annotations/all_valid.json", "valid_videos/videos")):
        for v, x in json.load(open(PT / fn)).items():
            p = PT / d / f"{v}.mp4"
            if p.exists() and not x["metadata"].get("is_camera_moving"):
                ann[v] = (x, p)
    seen = set()
    if a.skip:
        for f in a.skip.glob("screen_*.jsonl"):
            seen |= {json.loads(l)["video"] for l in open(f)}
    vids = [v for v in sorted(ann) if v not in seen][a.shard:: a.nsh]
    log = open(a.out / f"screen_{a.shard}.jsonl", "a")
    for v in vids:
        x, p = ann[v]
        m = x["metadata"]
        Hv, Wv = m["resolution"]
        if Wv < Hv:
            continue
        fps = float(m["frame_rate"])
        names = {o["id"]: o["label"] for o in x["object_tracking"]}
        acs = [ac for ac in x["action_localisation"] if ac["label"] in CLASSES]
        if not acs or (want is not None and not any(f"pair_{v}_{ac['id']:03d}" in want for ac in acs)):
            continue
        try:
            V = decode_12fps(p, fps)
        except Exception as e:  # noqa: BLE001
            print(v, "decode failed", e, flush=True)
            continue
        for ac in acs:
            lab = ac["label"]
            f0, f1 = ac["frame_ids"]
            s0 = int(round(f0 / fps * FPS)) - TE
            e1 = int(round(f1 / fps * FPS)) - s0
            if s0 < 0 or e1 > 40 or s0 + T > len(V):
                continue
            name = f"pair_{v}_{ac['id']:03d}"
            if want is not None and name not in want:
                continue
            F = V[s0: s0 + T]
            cls = CLASSES[lab]
            obj = [o for o in x["object_tracking"] if o["id"] in ac["parent_objects"]]
            res, st = build(F, e1, box_mask(obj, f0) if obj else None)
            objs = [names[i] for i in ac["parent_objects"] if i in names]
            split = "eval" if int(hashlib.md5(v.encode()).hexdigest(), 16) % 10 == 0 else "train"
            row = {"pair": name, "video": v, "label": lab, "cls": cls, "objs": objs, "split": split, "f0": f0, "f1": f1, "fps": fps,
                   "e1": e1, "keep": res is not None, **st}
            log.write(json.dumps(row) + chr(10))
            log.flush()
            row["split"] = split = "b9" if int(hashlib.md5(v.encode()).hexdigest(), 16) % 5 == 0 else "train2" if a.skip else split
            if res is not None and (a.save or want is not None):
                S, z, state = res
                row["prompt"] = prompt_of(lab, objs)
                buf, off = SC.enc_video(F)
                pl = cv2.imencode(".jpg", cv2.cvtColor(S[-1], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 98])[1]
                np.savez(a.out / f"{name}.npz", tgt=buf, off=off, plate=pl, t_e=np.int32(TE), insert_mask=state, zone=z,
                         meta=np.frombuffer(json.dumps({"kind": "ptest_state", **row}).encode(), np.uint8))
    print("shard", a.shard, "done", flush=True)


if __name__ == "__main__":
    main()
