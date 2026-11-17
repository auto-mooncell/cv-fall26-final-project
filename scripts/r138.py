"""Round 138 (pre-registered 1257120): router v2 with an AUTOMATIC mover. The mover text comes from Qwen3-VL-32B shown only
the source video (8 frames) and the user's edit request; tracking and contact are round 128 unchanged.
  vlm     (cosmos25, GPU)        -> runs/r138/mover_auto.json  {set: {item: {"auto": text|None, "raw": .., "named": ..}}}
  track   (PCVE eval env, GPU)   -> runs/r138/mover/<set>_<item>.npz   (r128_mover with the automatic text)
  contact (cv2)                  -> runs/r138/contact_<set>.json      (r128_contact features)
Usage: python r138.py vlm | track | contact"""
import json, os, re, sys
from pathlib import Path
import numpy as np
R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
O = R / "runs/r138"
SETS = {"r69": R / "runs/r69/rm", "r73": R / "runs/r73"}
KS = (0, 11, 22, 33, 44, 55, 66, 80)
Q = ('These are {n} frames, in time order, of a video. A user asks an editor to remove an object: "Remove {obj}." '
     '(the user describes it as: "{words}").\n'
     'Which object or person in the video MOVES and could touch, push, hit, land on, rest on, pick up or otherwise be '
     'affected by the object to be removed? Answer with one short noun phrase that an object detector can find '
     '(e.g. "red ball", "person\'s hand"), or "none" if no moving object comes near it. Output only the phrase.')


def items(st):
    its = json.load(open(SETS[st] / "items.json"))
    for it, v in sorted(its.items()):
        if v.get("dropped") or v.get("kind", "remove") != "remove":
            continue
        yield it, v


def request(v):
    w = v["words"].strip().rstrip(".")
    w = re.sub(r"^removed\s+", "", w, flags=re.I)
    obj = v["obj"].strip().rstrip(".")
    return obj, w


def vlm():
    import imageio.v3 as iio
    from PIL import Image
    import r31_predict as P
    O.mkdir(parents=True, exist_ok=True)
    p = O / "mover_auto.json"
    out = json.load(open(p)) if p.exists() else {}
    m = None
    for st in SETS:
        out.setdefault(st, {})
        for it, v in items(st):
            if it in out[st]:
                continue
            if m is None:
                m = P.VLM("qwen3vl")
            vid = iio.imread(str(R / v["src"] / "src.mp4"), plugin="pyav")
            ks = [min(k, len(vid) - 1) for k in KS]
            obj, w = request(v)
            t = m.ask([Image.fromarray(vid[k]).resize((640, 360)) for k in ks], Q.format(n=len(ks), obj=obj, words=w), max_new=24)
            a = t.strip().strip('".').split("\n")[0].strip().strip('".')
            leak = any(tok in (obj + " " + w).lower() for tok in v["mover"].lower().split() if len(tok) > 3)
            out[st][it] = {"auto": None if a.lower() in ("none", "") else a, "raw": t, "named": v["mover"], "side": v["side"],
                           "request_mentions_named_mover_word": leak}
            json.dump(out, open(p, "w"), indent=1)
            print(st, it, "| auto:", a, "| named:", v["mover"], flush=True)


def track():
    import r128_mover as M
    auto = json.load(open(O / "mover_auto.json"))
    M.OUT = O / "mover"
    orig = M.items

    def items_auto(st):
        for it, v, sp in orig(st):
            a = auto[st][it]["auto"]
            yield it, dict(v, mover=a if a else "__none__"), sp
    M.items = items_auto
    M.OUT.mkdir(parents=True, exist_ok=True)
    # an item with no automatic mover: write the 'none' file without calling the detector
    for st in SETS:
        for it, v in items(st):
            if not auto[st][it]["auto"]:
                d = M.OUT / f"{st}_{it}.npz"
                if not d.exists():
                    np.savez_compressed(d, none=np.zeros(1))
    sys.argv = ["r128_mover.py", *SETS]
    M.main()


def contact():
    import r128_contact as Cn
    base = {"r69": "runs/r69/rm/tracks/orig/r69_{}__s0.npz", "r73": "runs/r73/tracks/orig/r73_{}__s0.npz"}
    for st in SETS:
        its = {k: v for k, v in json.load(open(SETS[st] / "items.json")).items() if not v.get("dropped")}
        out = {}
        for it, v in sorted(its.items()):
            rem = Cn.unpack(np.load(R / base[st].format(it))["removed__mask"])
            z = np.load(O / "mover" / f"{st}_{it}.npz")
            if "key__mask" not in z.files:
                out[it] = {"side": v["side"], "key": False}
                continue
            key = Cn.unpack(z["key__mask"])
            out[it] = {"side": v["side"], "key": True, **{f"d{d}": Cn.feats(rem, key, d) for d in (0.0, 0.15, 0.3)}}
        json.dump(out, open(O / f"contact_{st}.json", "w"), indent=1)
        print("written", st, len(out), flush=True)


if __name__ == "__main__":
    {"vlm": vlm, "track": track, "contact": contact}[sys.argv[1]]()
