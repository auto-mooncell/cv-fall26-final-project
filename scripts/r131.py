"""Round 131 (consequential additions on real video): on-path insertions built automatically on the
round-69 set-R hit clips (fixed camera). Per clip: the mover's track (round 128) and the hit object X (round-69 track);
X's frame-11 cut-out is pasted, unchanged in size, at the mover's position at the first of 50 / 60 / 70 / 80 % of its path length between frame 11 and
its first contact with X, bottom on the mover's bottom. So the mover reaches the added copy first: in the source it passes
that spot freely, after the edit it must react there (the on-path rule of rounds 49-51). Items whose mover has no contact
with X after frame 12, travels < 40 px before it, or whose new box overlaps X or the mover at frames <= 11 are skipped.
  build -> runs/r131/{items.json, edit/<it>/{src.npy, none.npy}, inputs_L/<it>/{src.mp4, none.mp4, meta.json, prompt.txt},
           place.jpg}
Prompt (L arm): the round-69 scene caption + one consequence sentence from a template (the contact is given by construction)."""
import json, os, sys, subprocess
from pathlib import Path
import cv2, numpy as np
R = Path("/path/to/project")
S69 = R / "runs/r69/rm"
O = R / "runs/r131"
FF = "/path/to/tools/ffbin/ffmpeg"
W6, H6 = 640, 360


def unpack(m):
    return np.unpackbits(m, axis=1)[:, :W6 * H6].reshape(len(m), H6, W6).astype(bool)


def up(m):
    return cv2.resize(m.astype(np.uint8), (960, 544), interpolation=cv2.INTER_NEAREST) > 0


def mp4(frames, p):
    pr = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x544", "-r", "24", "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", str(p)], stdin=subprocess.PIPE)
    pr.communicate(np.ascontiguousarray(frames).astype(np.uint8).tobytes())


def build():
    items = json.load(open(S69 / "items.json"))
    cap = json.load(open(S69 / "caption.json"))
    contact = json.load(open(R / "runs/r128/contact_r69.json"))
    out, skipped, thumbs = {}, {}, []
    for it, v in sorted(items.items()):
        if v.get("dropped"):
            continue
        c = contact[it]
        if not c.get("key"):
            skipped[it] = "mover not tracked"; continue
        key = unpack(np.load(R / f"runs/r128/mover/r69_{it}.npz")["key__mask"])
        if v["side"] == "hit":  # path end = first contact with X
            first = c.get("d0.3", {}).get("first")
            if not first:
                skipped[it] = "no mover-X contact"; continue
        else:  # null clips (amendment, same night, before any render): the mover's whole tracked path after frame 11
            tr = [t for t in range(12, len(key)) if key[t].any()]
            if not tr:
                skipped[it] = "mover not tracked"; continue
            first = tr[-1]
        X = unpack(np.load(S69 / "tracks/orig" / f"r69_{it}__s0.npz")["removed__mask"])
        cen = []
        for t in range(11, first + 1):
            ys, xs = np.nonzero(key[t])
            cen.append((xs.mean(), ys.mean(), ys.max()) if len(xs) else None)
        pts = [p for p in cen if p]
        if len(pts) < 3:
            skipped[it] = "mover not tracked"; continue
        d = np.cumsum([0] + [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])])
        if d[-1] < 40 * W6 / 960:
            skipped[it] = f"mover path {d[-1]:.0f}px"; continue
        x11 = up(X[11])
        ys, xs = np.nonzero(x11)
        if not len(xs):
            skipped[it] = "X empty at 11"; continue
        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        w, h = bx1 - bx0, by1 - by0
        sx, sy = 960 / W6, 544 / H6
        xb = np.zeros((544, 960), bool); xb[by0:by1, bx0:bx1] = True
        xbd = cv2.dilate(xb.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        early = np.zeros((544, 960), bool)
        for t in range(8, 12):  # amendment c: the copy appears at the edit time t_e = 8 (frames 0-7 stay the source)
            early |= up(key[t])
        f11 = np.load(S69 / "edit" / it / "src.npy", mmap_mode="r")[11]
        edges = cv2.Canny(cv2.cvtColor(np.ascontiguousarray(f11), cv2.COLOR_RGB2GRAY), 60, 160) > 0
        med_e = max(edges.mean(), 1e-3)
        why = None
        for frac in (0.5, 0.6, 0.7, 0.8):  # first position along the path clear of X and of the mover's frames 0-11
            j = int(np.searchsorted(d, d[-1] * frac))
            cx, cy, by = pts[min(j, len(pts) - 1)]
            nx0 = int(round(cx * sx - w / 2)); ny1 = int(round(by * sy)); ny0 = ny1 - h; nx1 = nx0 + w
            if nx0 < 0 or ny0 < 0 or nx1 > 960 or ny1 > 544:
                why = "box off frame"; continue
            nb = np.zeros((544, 960), bool); nb[ny0:ny1, nx0:nx1] = True
            if (nb & xbd).any():
                why = "overlaps X"; continue
            if (nb & early).any():
                why = "on the mover at 8-11"; continue
            if v["side"] != "hit" and edges[nb].mean() > 1.5 * med_e:  # amendment c: null-clip paths cross other objects
                why = "spot not empty"; continue
            why = None
            break
        if why:
            skipped[it] = why; continue
        src = np.load(S69 / "edit" / it / "src.npy")
        patch = src[11][by0:by1, bx0:bx1].astype(np.float32)
        a = cv2.GaussianBlur(x11[by0:by1, bx0:bx1].astype(np.float32), (5, 5), 1.2)[..., None]
        none = src.astype(np.float32).copy()
        none[8:, ny0:ny1, nx0:nx1] = a * patch + (1 - a) * none[8:, ny0:ny1, nx0:nx1]  # appears at t_e = 8
        none = none.round().clip(0, 255).astype(np.uint8)
        nit = it.replace("rm", "on").replace("null", "onN")
        ed = O / "edit" / nit; ed.mkdir(parents=True, exist_ok=True)
        np.save(ed / "src.npy", src); np.save(ed / "none.npy", none)
        obj = v["obj"].replace("the ", "", 1) if v["obj"].startswith("the ") else v["obj"]
        side = "left" if (nx0 + nx1) / 2 < 480 else "right"
        words = f"added a second {obj} on the {v['mover']}'s path, between it and the original one" if v["side"] == "hit" else f"added a second {obj} on the {v['mover']}'s path"
        O_ = (f"The {v['mover']} reaches the added {obj} first and visibly reacts there (it is stopped, deflected or knocks "
              f"the added {obj} over) instead of passing through that spot.")
        cons = (f" A second {obj} now stands in the path of the {v['mover']}; the {v['mover']} "
                f"hits the second {obj} first and is stopped or deflected by it, and the second {obj} is pushed or knocked over.")
        ind = O / "inputs_L" / nit; ind.mkdir(parents=True, exist_ok=True)
        if not (ind / "none.mp4").exists():
            mp4(none, ind / "none.mp4"); mp4(src, ind / "src.mp4")
        json.dump({"pair": nit, "t_e": 8, "frames": 96, "arm": "r131 L", "kind": "insert-on"}, open(ind / "meta.json", "w"))
        (ind / "prompt.txt").write_text("A fixed camera films the following scene. " + cap.get(it, "").strip() + cons)
        out[nit] = {"kind": "insert", "side": "on", "src": v["src"], "box": [int(nx0), int(ny0), int(nx1), int(ny1)],
                    "mover": v["mover"], "obj": f"a second {obj}", "words": words, "O": O_, "from": it, "contact": first,
                    "kstar": int(11 + j)}
        th = none[min(95, 11 + j)].copy(); cv2.rectangle(th, (nx0, ny0), (nx1, ny1), (255, 0, 0), 2)
        thumbs.append(cv2.resize(th, (320, 181)))
        print(nit, out[nit]["box"], "contact", first, flush=True)
    json.dump(out, open(O / "items.json", "w"), indent=1)
    json.dump(skipped, open(O / "skipped.json", "w"), indent=1)
    if thumbs:
        rows = [np.concatenate(thumbs[i:i + 6] + [np.zeros_like(thumbs[0])] * (6 - len(thumbs[i:i + 6])), 1) for i in range(0, len(thumbs), 6)]
        cv2.imwrite(str(O / "place.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print("items", len(out), "skipped", len(skipped), skipped, flush=True)


if __name__ == "__main__":
    build()
