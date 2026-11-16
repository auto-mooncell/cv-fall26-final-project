"""Round 99f (round-99e input check: Qwen keyframe edits with a reference image copied the reference's layout (0165:
the subject redrawn in the centre at frame 80 while the real one has left the frame -> two people) and its texture
(over-sharpened keyframes, a visible jump at frame 16). Every hand-built propagation (99b-e) added its own artifacts.
Generator-first, as for the PCVE deletes (round 105b): H3 gets the edited frame 0 (pinned), the round-99e caption that
names the style and the edited objects, and the SOURCE video only as a weak structure / motion hint (injected at sigma
0.9 inside the region); it renders the rest itself.
  creative_edit / global_style: region = whole frame from frame 1
  background_change: region = everything but the subject's SAM 2 mask (eroded 7 px), so the subject stays the source
  prep (cosmos25) -> runs/r99/inputs_R6/<vid>/{none.mp4 = [edit, source 1..], src.mp4 = source, prompt.txt}, zones_R6
  usage: r99f.py prep VID,VID,... | all"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402
from r99b import IDX  # noqa: E402
from r99c import mask_of  # noqa: E402

CATS = ("creative_edit", "global_style", "background_change")


def prep(which):
    import r30_inputs as R30
    vl = json.load(open(C.O / "vlm.json"))
    vl.update(json.load(open(C.O / "vlm_r5.json")))
    (C.O / "zones_R6").mkdir(exist_ok=True)
    items = C.items()
    vids = [v for v in items if items[v]["cat"] in CATS] if which == "all" else which.split(",")
    for vid in vids:
        cat = items[vid]["cat"]
        d = C.O / "inputs_R6" / vid
        if (d / "meta.json").exists():
            continue
        s = C.src(vid)
        T = len(s)
        ed = np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB"))
        if cat == "background_change" and (C.O / "qedit_kf" / f"{vid}_0.png").exists():
            ed = np.asarray(Image.open(C.O / "qedit_kf" / f"{vid}_0.png").convert("RGB"))  # the narrower keep instruction
        cond = s.copy()
        cond[0] = ed
        z = np.ones((T, C.H, C.W), bool)
        if cat == "background_change":
            m = mask_of(vid)
            for t in range(T):
                z[t] = ~(cv2.erode(m[t], np.ones((7, 7), np.uint8)) > 0)
        z[0] = False
        zz = np.stack([cv2.resize(f.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0 for f in z])[IDX]
        np.savez_compressed(C.O / "zones_R6" / f"{vid}.npz", zone=np.packbits(zz.reshape(-1)))
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", cond[IDX])
        R30.write(d / "src.mp4", s[IDX])
        (d / "prompt.txt").write_text(vl[vid].get("caption", items[vid]["prompt"]).strip() + "\n")
        json.dump({"pair": vid, "t_e": 0, "frames": 96, "arm": "r99f generator-first", "kind": cat}, open(d / "meta.json", "w"))
        print(vid, cat, "zone %.3f" % zz[1:].mean(), flush=True)


def collect():
    (C.O / "R6").mkdir(exist_ok=True)
    for p in sorted((C.O / "h3_R6").glob("*__f1_s42.npz")):
        vid = p.name.split("__")[0]
        dst = C.O / "R6" / f"{vid}.npz"
        if not dst.exists():
            C.save(dst, np.load(p)["gen"])
    print("collected", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(sys.argv[2])
    else:
        collect()
