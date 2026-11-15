"""Round 96: the VLM only saw six
keyframes, so it could not know how fast each object moves, when / where it stops, or when contacts happen; it
guessed (speed edits read as stopping-distance ratios, k 3-8 where GT barely changes, cars that never stop). The
harness measures these from the SOURCE tracks (no GT) and states them in the prompt as a person would. Nothing else
changes: same keyframes, same answer formats (deletes F2e, SET F3), same aggregation.
  kin KIND VLM_SRC OUT  (cosmos25) -> OUT/vlm/<id>/{keys.jpg, edited.jpg, bodies.json (links), kin.txt}
  ask:   deletes  R91_OUT=OUT R91_EVID=1 R91_CALLS=5 R91_KIN=1 r91.py ask
         SET      R94_OUT=OUT R94_KIN=1 r94.py ask"""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))


def direction(d):
    x, y = d
    h = "right" if x > 0 else "left"
    v = "down" if y > 0 else "up"
    if abs(x) > 2.5 * abs(y):
        return h
    if abs(y) > 2.5 * abs(x):
        return v
    return f"{h} and {v}"


def kin_text(case, labels):
    import tracks as TR
    T, t_e = case["T"], case["t_e"]
    names = [n for n in labels if n in case["inputs"]]
    U = {n: TR.fill(case["inputs"][n]["uv"]).astype(np.float64)[:T] for n in names}
    rad = {n: float(case["inputs"][n]["r"]) for n in names}
    lines = ["Measured motion in the ORIGINAL video (from object tracking; image coordinates in pixels, 1280 x 720, "
             "x to the right, y downwards; speed in pixels per frame; 24 frames per second):"]
    for n in names:
        u = U[n]
        if np.isnan(u).any():
            lines.append(f"- {labels[n]}: not tracked reliably.")
            continue
        sp = np.r_[0.0, np.linalg.norm(np.diff(u, axis=0), axis=1)]
        sm = np.convolve(sp, np.ones(3) / 3, mode="same")
        moving = sm > 0.7
        segs, a = [], None
        for t in range(T):
            if moving[t] and a is None:
                a = t
            if (not moving[t] or t == T - 1) and a is not None:
                b = t if not moving[t] else T - 1
                if b - a >= 2:
                    segs.append((a, b))
                a = None
        s = f"- {labels[n]}: at frame {t_e} at ({u[t_e][0]:.0f}, {u[t_e][1]:.0f}), speed {sm[t_e]:.1f}"
        if sm[t_e] > 0.7:
            dd = u[min(t_e + 3, T - 1)] - u[max(t_e - 3, 0)]
            s += f" moving {direction(dd)}"
        s += "."
        if not segs:
            s += " Never moves."
        else:
            parts = []
            for a, b in segs:
                peak = float(sm[a:b + 1].max())
                dist = float(sp[a + 1:b + 1].sum())
                parts.append(f"moves from frame {a} to frame {b} ({direction(u[b] - u[a])}, {dist:.0f} px, peak speed {peak:.1f}), "
                             f"then {'stops' if b < T - 1 else 'is still moving at the end'} at ({u[b][0]:.0f}, {u[b][1]:.0f})")
            s += " It " + "; then it ".join(parts) + "."
        tot = float(sp[t_e + 1:].sum())
        s += f" Distance covered after frame {t_e}: {tot:.0f} px; position at the last frame {T - 1}: ({u[-1][0]:.0f}, {u[-1][1]:.0f})."
        lines.append(s)
    if os.environ.get("R96_V2") == "1":  # round 96b: speed timeline + mask-based contacts
        return kin_text2(case, labels, names, U, lines)
    cont = []
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a, b = names[x], names[y]
            if np.isnan(U[a]).any() or np.isnan(U[b]).any():
                continue
            d = np.linalg.norm(U[a] - U[b], axis=1)
            close = d < 1.15 * (rad[a] + rad[b])
            for t in range(T):
                if close[t] and (t == 0 or not close[t - 1]):
                    cont.append((t, labels[a], labels[b]))
    if cont:
        lines.append("Close approaches (possible contacts; centres closer than their combined radius): "
                     + "; ".join(f"{p} and {q} from frame {t}" for t, p, q in sorted(cont)[:12]) + ".")
    return "\n".join(lines)


def kin_text2(case, labels, names, U, lines):
    """v2: per object the speed every 4 frames (so braking before a contact is visible), and contacts from the
    tracked masks touching (1 px apart at 640 x 360) instead of a radius rule (tall dominoes all 'touched')."""
    import cv2
    T, t_e = case["T"], case["t_e"]
    out = [lines[0]]
    for n, line in zip(names, lines[1:]):
        out.append(line)
        u = U[n]
        if np.isnan(u).any():
            continue
        sp = np.r_[0.0, np.linalg.norm(np.diff(u, axis=0), axis=1)]
        sm = np.convolve(sp, np.ones(3) / 3, mode="same")
        last = max([t for t in range(T) if sm[t] > 0.7] or [0])
        ts = list(range(max(t_e - 8, 0), min(last + 5, T), 4))
        if ts:
            out.append(f"  speed of {labels[n]} by frame: " + ", ".join(f"f{t} {sm[t]:.1f}" for t in ts)
                       + (f"; below 0.7 from frame {last + 1} on" if last + 1 < T else ""))
    st = case.get("src_raw", {})
    k3 = np.ones((3, 3), np.uint8)
    ev = []
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a, b = names[x], names[y]
            if a not in st or b not in st:
                continue
            ma, mb = st[a]["mask"], st[b]["mask"]
            touch = np.array([bool((cv2.dilate(ma[t].astype(np.uint8), k3) & mb[t].astype(np.uint8)).any()) if ma[t].any() and mb[t].any() else False
                              for t in range(min(T, len(ma), len(mb)))])
            t = 0
            while t < len(touch):
                if touch[t]:
                    e = t
                    while e + 1 < len(touch) and touch[e + 1]:
                        e += 1
                    ev.append((t, labels[a], labels[b], e))
                    t = e + 1
                else:
                    t += 1
    if ev:
        out.append("Contacts seen in the tracked object outlines (touching): "
                   + "; ".join(f"{p} and {q} frames {t}-{e}" for t, p, q, e in sorted(ev)[:16]) + ".")
    else:
        out.append("No two tracked outlines ever touch.")
    return chr(10).join(out)


def kin(kind, vlm_src, out):
    import r95
    vlm_src, out = R / vlm_src, R / out
    n = 0
    for d in sorted(vlm_src.iterdir()):
        if not (d / "bodies.json").exists():
            continue
        i = d.name
        o = out / "vlm" / i
        if (o / "kin.txt").exists():
            continue
        b = json.load(open(d / "bodies.json"))
        case, _ = r95.load_case(i, kind)
        if case is None:
            continue
        o.mkdir(parents=True, exist_ok=True)
        for g in ("keys.jpg", "edited.jpg", "bodies.json"):
            if (d / g).exists() and not (o / g).exists():
                os.symlink(os.path.realpath(d / g), o / g)
        (o / "kin.txt").write_text(kin_text(case, b["labels"]) + "\n")
        n += 1
    print("kin", n, flush=True)


if __name__ == "__main__":
    kin(*sys.argv[2:5])
