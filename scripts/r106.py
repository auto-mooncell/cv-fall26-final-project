"""Round 106 (planner format F4; rounds 94-96b: the F3 answer "same path, k x the distance" cannot express a new path:
a ball dropping straight down, bouncing in place, rebounding, rolling back. The planners of round 96b repeatedly
reported "the format cannot express a reversal"; the user's failure videos showed the resulting frozen / floating
bodies). F4 per labelled object, chosen by the planner:
  "unchanged"                       -> the source track
  ["from", f, k]                    -> F3 (kept for plain speed changes)
  ["path", [[f1, x1, y1], ...]]     -> waypoints in IMAGE PIXELS (1280 x 720); source track until f1, then piecewise
                                       linear through the waypoints, held at the last one (a body that leaves the
                                       frame: a waypoint outside the image, then NaN = gone)
The keyframe sheet gets a 100 px coordinate grid; the text gives every object's measured source position at each
keyframe (no GT anywhere). SET first (92 cases, keyframes and kinematics of round 96b, runs/r96s2/vlm).
  dump   -> runs/r106/ask/batchNN/<case>/{keys_grid.jpg, prompt.txt, meta.json}
  apply  -> runs/r106/pred/<case>.npz from runs/r106/answers/<case>.json
  score  -> runs/r106/track.json: track-PES (dev / test) vs F3+G1 (runs/r98s/track.json)"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path[:0] = [str(R / "scripts"), str(R / "src")]
O = R / "runs/r106"
SRC = R / "runs/r96s2/vlm"

PROMPT4 = """You are predicting the physical consequence of an edit to a simulated video.
The image shows six frames of the ORIGINAL video in time order (frame numbers at the top left), with a coordinate grid
in image pixels (the full frame is 1280 x 720; x to the right, y downwards; grid lines every 100 px, labelled).
Every tracked object is circled and labelled with a letter.
Edit instruction: "{instr}"
The edit changes a physical property of object {tl} from frame {te} on; nothing else in the scene changes.

For every labelled object ({labels}), predict where it is in the EDITED video. Choose for each object one of:
- "unchanged": it moves exactly as in the original video.
- ["from", f, k]: as in the original until frame f, then along the SAME path, covering k times the original distance
  from frame f on (k = 0 stops it at frame f). Use this only when the path itself does not change.
- ["path", [[f1, x1, y1], [f2, x2, y2], ...]]: as in the original until frame f1, then through these image positions
  (object centre, pixels) at these frames, moving in straight lines between them, and staying at the last one. Use
  this whenever the path changes shape: it falls straight down, bounces in place or higher / lower, rebounds or rolls
  back, stops somewhere else, or leaves the frame (then give a last waypoint outside 0..1280 x 0..720). A resting
  object must rest on a surface (the floor, a table, a ramp), never in mid-air; give enough waypoints to show each
  bounce (the top and the contact of every hop).
Reason physically about how the property change alters the changed object's motion and every contact with other
objects. An object that never interacts with the changed object, directly or through a chain of contacts, is
"unchanged". Frames are integers from {te} to 95.
Answer with a JSON object only, as the last line, for example:
{{"A": "unchanged", "B": ["from", 12, 0.5], "C": ["path", [[20, 640, 300], [30, 650, 420], [40, 660, 360], [50, 665, 420]]]}}"""


def grid(img_path, out_path):
    import cv2
    im = cv2.imread(str(img_path))
    H, W = im.shape[:2]
    tw, th = W // 3, H // 2  # 3 x 2 tiles of a 1280 x 720 frame
    sx, sy = tw / 1280, th / 720
    ov = im.copy()
    for r in range(2):
        for c in range(3):
            x0, y0 = c * tw, r * th
            for gx in range(100, 1280, 100):
                X = int(x0 + gx * sx)
                cv2.line(ov, (X, y0), (X, y0 + th), (255, 255, 255), 1)
                if r == 1 or True:
                    cv2.putText(ov, str(gx), (X + 2, y0 + th - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 255, 255), 1)
            for gy in range(100, 720, 100):
                Y = int(y0 + gy * sy)
                cv2.line(ov, (x0, Y), (x0 + tw, Y), (255, 255, 255), 1)
                cv2.putText(ov, str(gy), (x0 + 2, Y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 255, 255), 1)
    cv2.imwrite(str(out_path), cv2.addWeighted(ov, 0.35, im, 0.65, 0), [cv2.IMWRITE_JPEG_QUALITY, 92])


def positions(case, b):
    import tracks as TR
    inv = b["labels"]
    lines = ["Measured centre of each object in the ORIGINAL video at the keyframes (pixels):"]
    for n, L in inv.items():
        if n not in case["inputs"]:
            continue
        u = TR.fill(case["inputs"][n]["uv"])
        pts = [f"f{k} ({u[min(k, len(u) - 1)][0]:.0f}, {u[min(k, len(u) - 1)][1]:.0f})" for k in b["keyframes"]]
        lines.append(f"- {L}: " + ", ".join(pts))
    return "\n".join(lines)


def dump():
    import r85
    sets = r85.sets()
    if (O / "ask").exists():
        shutil.rmtree(O / "ask")
    todo = sorted(d for d in SRC.iterdir() if (d / "bodies.json").exists())
    for k, d in enumerate(todo):
        b = json.load(open(d / "bodies.json"))
        case, _ = r85.load85(sets[d.name])
        bd = O / "ask" / f"batch{k // 8:02d}" / d.name
        bd.mkdir(parents=True)
        grid(d / "keys.jpg", bd / "keys_grid.jpg")
        q = PROMPT4.format(instr=b["instruction"], te=b["t_e"], tl=" and ".join(b["targets"]) or "?",
                           labels=", ".join(b["labels"].values()))
        kin = (d / "kin.txt").read_text() if (d / "kin.txt").exists() else ""
        (bd / "prompt.txt").write_text(positions(case, b) + "\n\n" + kin + "\n\n" + q)
        (bd / "meta.json").write_text(json.dumps({"kind": "SET", "images": ["keys_grid.jpg"]}))
    print(len(todo), "cases", (len(todo) + 7) // 8, "batches")


def plan_pred(case, b, ans, T):
    import r94
    import tracks as TR
    inv = {v: k for k, v in b["labels"].items()}
    pred = {}
    for n in case["inputs"]:
        if n == TR.INS:
            continue
        u = TR.fill(case["inputs"][n]["uv"]).astype(np.float64)[:T]
        L = b["labels"].get(n)
        p = ans.get(L, "unchanged") if L else "unchanged"
        if isinstance(p, list) and p and p[0] == "path" and len(p) > 1 and p[1]:
            wp = sorted([w for w in p[1] if isinstance(w, (list, tuple)) and len(w) == 3], key=lambda w: w[0])
            out = u.copy()
            f1 = int(max(0, min(T - 1, wp[0][0])))
            fs = np.array([w[0] for w in wp], float)
            xs = np.array([w[1] for w in wp], float)
            ys = np.array([w[2] for w in wp], float)
            # from the source position at f1 to the first waypoint, then through the waypoints
            if fs[0] > f1 or len(fs) == 1:
                pass
            for t in range(f1, T):
                out[t] = (np.interp(t, fs, xs), np.interp(t, fs, ys))
            gone = (xs[-1] < 0) | (xs[-1] > 1280) | (ys[-1] < 0) | (ys[-1] > 720)
            if gone:
                tl = int(fs[-1])
                out[min(tl, T):] = np.nan
            pred[n] = out
        elif isinstance(p, list) and p and p[0] == "from":
            f, k = int(p[1]), float(p[2])
            pred[n] = r94.scaled(u, f, k, T)
            if os.environ.get("R94_GEOM", "G1") == "G1":  # the round-98 rule, as in F3+G1
                seg = np.linalg.norm(np.diff(u[f:T], axis=0), axis=1)
                cum = np.concatenate([[0.0], np.cumsum(seg)])
                for t in range(f, T):
                    if k * cum[t - f] > cum[-1]:
                        pred[n][t] = u[T - 1]
        else:
            pred[n] = u
    return pred


def apply_score():
    import r85
    import tracks as TR
    sets = r85.sets()
    split = json.load(open(R / "runs/split_r88.json"))
    (O / "pred").mkdir(parents=True, exist_ok=True)
    res = {}
    for f in sorted((O / "answers").glob("*.json")):
        i = f.stem
        b = json.load(open(SRC / i / "bodies.json"))
        e = sets[i]
        case, _ = r85.load85(e)
        T = case["T"]
        ans = json.load(open(f))
        pred = plan_pred(case, b, ans, T)
        np.savez_compressed(O / "pred" / f"{i}.npz", **pred)
        if not case.get("gt"):
            continue
        noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
        tp, t0 = TR.track_error(pred, case), TR.track_error(noedit, case)
        if t0 == t0 and tp == tp:
            res[i] = {"half": "dev" if e["scene"] in split["dev"] else "test", "tpes": max(-1.0, 1 - tp / max(t0, 1e-9)),
                      "kinds": {L: (a[0] if isinstance(a, list) else a) for L, a in ans.items()}}
    json.dump(res, open(O / "track.json", "w"), indent=1)
    old = json.load(open(R / "runs/r98s/track.json"))
    old = old.get("per_case", old)
    ks = [k for k in res if k in old and isinstance(old[k], dict) and "tpes" in old[k]]
    for h in ("dev", "test", None):
        kk = [k for k in ks if h is None or res[k]["half"] == h]
        if kk:
            print(h or "all", "n", len(kk), "F4", round(float(np.mean([res[k]["tpes"] for k in kk])), 3),
                  "F3+G1", round(float(np.mean([old[k]["tpes"] for k in kk])), 3), flush=True)
    np_ = sum(1 for v in res.values() if "path" in v["kinds"].values())
    print("cases using a path answer:", np_, "of", len(res))




# ---------------- deletes (F4-D) ----------------
SRC_D = R / "runs/r96d2/vlm"
PROMPT4D = """You are predicting the physical consequence of an edit to a simulated video.
The image shows six frames of the ORIGINAL video in time order (frame numbers at the top left), with a coordinate grid
in image pixels (the full frame is 1280 x 720; x to the right, y downwards; grid lines every 100 px, labelled).
Every tracked object is circled and labelled with a letter; the object labelled X is the one the edit removes.
Edit instruction: "{instr}" (X is removed from frame {te} onwards and no longer exists.)

For every other labelled object ({labels}), predict where it is in the EDITED video. Choose for each object one of:
- "unchanged": it moves exactly as in the original video (X never touched it, directly or through a chain of contacts).
- ["still", f]: it stays where it is at frame {te} and never moves (in the original it was set in motion only by X, or
  by something X pushed); f = the frame where that contact happens in the original.
- ["continue", f]: as in the original until frame f, where X would have touched it, then it keeps going in the same
  direction and speed because X is not there to stop or deflect it.
- ["path", [[f1, x1, y1], [f2, x2, y2], ...]]: as in the original until frame f1, then through these image positions
  (object centre, pixels) at these frames, moving in straight lines between them, and staying at the last one. Use this
  whenever the new motion is neither of the above (it rolls on and stops somewhere else, bounces off something else,
  leaves the frame: then give a last waypoint outside 0..1280 x 0..720). A resting object must rest on a surface.
Think about each contact in the original video: which object actually touched which (an object passing in front of
another, nearer the camera, has not touched it). Frames are integers from {te} to 95.
Answer with a JSON object only, as the last line, for example:
{{"A": "unchanged", "B": ["still", 14], "C": ["path", [[20, 640, 300], [40, 700, 420]]]}}"""


def dump_del():
    import random
    import r95
    out = O / "ask_del"
    if out.exists():
        shutil.rmtree(out)
    cases_ = sorted(d for d in SRC_D.iterdir() if (d / "bodies.json").exists())
    random.Random(1061).shuffle(cases_)
    mp = {}
    for k, d in enumerate(cases_):
        b = json.load(open(d / "bodies.json"))
        case, _ = r95.load_case(d.name, "DELETE")
        cid = f"d{k:03d}"
        mp[cid] = d.name
        bd = out / f"batch{k // 8:02d}" / cid
        bd.mkdir(parents=True)
        grid(d / "keys.jpg", bd / "keys_grid.jpg")
        others = [v for v in b["labels"].values() if v != "X"]
        q = PROMPT4D.format(instr=b["instruction"], te=b["t_e"], labels=", ".join(others))
        kin = (d / "kin.txt").read_text() if (d / "kin.txt").exists() else ""
        (bd / "prompt.txt").write_text(positions(case, b) + "\n\n" + kin + "\n\n" + q)
    json.dump(mp, open(O / "ask_del_map.json", "w"), indent=1)  # kept outside the folders the planners read
    print(len(mp), "delete cases", (len(mp) + 7) // 8, "batches")


def score_del():
    import r91
    import r95
    import r104
    import tracks as TR
    split = json.load(open(R / "runs/split_r88.json"))
    (O / "pred_del").mkdir(parents=True, exist_ok=True)
    res = {}
    for f in sorted((O / "answers_del").glob("*.json")):
        i = f.stem
        b = json.load(open(SRC_D / i / "bodies.json"))
        case, tgt = r95.load_case(i, "DELETE")
        T = case["T"]
        ans = json.load(open(f))
        inv = {v: k for k, v in b["labels"].items()}
        plan, tcs, paths = {}, {}, {}
        for L, a in ans.items():
            n = inv.get(L)
            if n is None or n == tgt:
                continue
            if isinstance(a, list) and a and a[0] == "path" and len(a) > 1 and a[1]:
                paths[n] = a[1]
            elif isinstance(a, list) and a and a[0] in ("still", "continue"):
                plan[n] = a[0]
                if a[0] == "continue" and len(a) > 1:
                    tcs[n] = int(a[1])
            elif a in ("still", "continue"):
                plan[n] = a
        pred = r91.plan_paths(case, tgt, plan, tcs)
        for n, wp in paths.items():
            u = TR.fill(case["inputs"][n]["uv"]).astype(np.float64)[:T]
            wp = sorted([w for w in wp if isinstance(w, (list, tuple)) and len(w) == 3], key=lambda w: w[0])
            fs, xs, ys = (np.array([w[j] for w in wp], float) for j in range(3))
            out = u.copy()
            for t in range(int(max(0, min(T - 1, fs[0]))), T):
                out[t] = (np.interp(t, fs, xs), np.interp(t, fs, ys))
            if xs[-1] < 0 or xs[-1] > 1280 or ys[-1] < 0 or ys[-1] > 720:
                out[min(int(fs[-1]), T):] = np.nan
            pred[n] = out
        np.savez_compressed(O / "pred_del" / f"{i}.npz", **pred)
        if not case.get("gt"):
            continue
        noedit = {k: TR.fill(v["uv"]) for k, v in case["inputs"].items() if k != TR.INS}
        if tgt in noedit:
            noedit[tgt] = np.full_like(noedit[tgt], np.nan)
        t0 = TR.track_error(noedit, case)
        tp = TR.track_error(pred, case)
        po = next((R / p / f"{i}.npz" for p in r104.PRED["DELETE"] if (R / p / f"{i}.npz").exists()), None)
        to = TR.track_error(dict(np.load(po)), case) if po else float("nan")
        if t0 == t0 and tp == tp:
            e = r95.r60.manifest()[i] if hasattr(r95, "r60") else None
            import r60
            e = r60.manifest()[i]
            res[i] = {"half": "dev" if e["scene"] in split["dev"] else "test", "tpes": max(-1.0, 1 - tp / max(t0, 1e-9)),
                      "tpes_old": max(-1.0, 1 - to / max(t0, 1e-9)) if to == to else None}
    json.dump(res, open(O / "track_del.json", "w"), indent=1)
    for h in ("dev", "test", None):
        kk = [k for k, v in res.items() if (h is None or v["half"] == h) and v["tpes_old"] is not None]
        if kk:
            print(h or "all", "n", len(kk), "F4-D", round(float(np.mean([res[k]["tpes"] for k in kk])), 3),
                  "D104 preds (F2e/r93)", round(float(np.mean([res[k]["tpes_old"] for k in kk])), 3), flush=True)


if __name__ == "__main__":
    {"dump": dump, "score": apply_score, "dump_del": dump_del, "score_del": score_del}[sys.argv[1]]()
