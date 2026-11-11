"""Round 53 region layer: which part of the frame the layer predicts is reached by motion, and the two pixel channels.
  vlm   (cosmos25 + cv)  Qwen3-VL-32B, greedy. Call 1: edited frame 11 + 6 source frames after it
                         + the arm-L text (state + layer text) -> JSON list of every object that moves after the edit,
                         including whatever starts the motion. Call 2, per name: its box on the edited frame alone.
                         -> runs/r53/region.json
  track (void env, SAM 2.1-large)  movers' tracks on the SOURCE from frame 11 (box prompts); for the four new items also
                         the removed objects' tracks (rm_boxes), saved where the round-51 baselines read removal masks
                         (runs/r51/tracks/orig/r53_<it>__s0.npz, key removed__mask). -> runs/r53/region/<it>_movers.npz
  build (cosmos25 + cv)  motion region = union of mover tracks from frame 11 on + the edit box, dilated 24 px;
                         keep = the rest -> region/<it>_keep.png. End frame = the frozen edited frame (cond frame 8) with
                         the movers' last-frame masks (dilated 4 px) copied from the last source frame -> region/<it>_end.png.
                         Check sheet runs/r53/region_check.jpg.
Items: the four in runs/r53/items.json and P141rm (round 49 inputs)."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

R = Path("/path/to/project")
O = R / "runs/r53"
sys.path.insert(0, str(R / "scripts"))
ITEMS = json.load(open(O / "items.json"))
IDS = list(ITEMS) + ["P141rm"]
W, H = 960, 544
HOLD = 9          # f1 feeding with t_e 8: frames 0..8 pinned, frame 8 repeated after
KS = (11, 22, 33, 48, 64, 95)
LIST = ('The first image is frame 11 of an EDITED video ({words}). The other {n} images are later '
        'frames of the ORIGINAL, unedited video, in time order.\nWhat happens next in the edited video, as predicted: '
        '"{text}"\nList every object in the FIRST image that moves at any time after this frame in the edited video '
        'according to the prediction, including whatever starts the motion (for example a rotating stick, or an object '
        'that falls from above). Do not list objects that stay where they are. Output only a JSON list of short, '
        'distinct object names that identify one object each in the first image, e.g. ["the purple domino", "the wooden stick"].')
BOX = 'Output only the bounding box of {name} in this image as JSON: {{"bbox_2d": [x1, y1, x2, y2]}} (0-1000 coordinates).'


def inp(it):
    return (R / "runs/r49/inputs_L/P141rm") if it == "P141rm" else (O / "inputs_L" / it)


def words(it):
    return json.load(open(R / "runs/r49/items.json"))["P141rm"]["words"] if it == "P141rm" else ITEMS[it]["words"]


def read(p):
    import av
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def box(t):
    m = re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", t)
    if not m:
        return None
    x1, y1, x2, y2 = (float(a) for a in m.groups())
    return [round(x1 * W / 1000), round(y1 * H / 1000), round(x2 * W / 1000), round(y2 * H / 1000)]


def vlm():
    import r31_predict as P
    p = O / "region.json"
    out = json.load(open(p)) if p.exists() else {}
    m = None
    for it in IDS:
        if it in out:
            continue
        if m is None:
            m = P.VLM("qwen3vl")
        none, src = read(inp(it) / "none.mp4"), read(inp(it) / "src.mp4")
        sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
        text = (inp(it) / "prompt.txt").read_text().strip()
        raw = m.ask([sz(none[11])] + [sz(src[k]) for k in KS], LIST.format(words=words(it), n=len(KS), text=text),
                    max_new=200)
        try:
            names = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
        except Exception:
            names = []
        movers = []
        for nm in names:
            t = m.ask([sz(none[11])], BOX.format(name=nm), max_new=80)
            movers.append({"name": nm, "box": box(t), "raw": t})
        out[it] = {"list_raw": raw, "movers": movers}
        json.dump(out, open(p, "w"), indent=1)
        print(it, [(v["name"], v["box"]) for v in movers], flush=True)


def track():
    sys.path.insert(0, str(R / "scripts"))
    import r51_track as T
    from sam2.build_sam import build_sam2_video_predictor
    reg = json.load(open(O / "region.json"))
    d = O / "region"
    d.mkdir(parents=True, exist_ok=True)
    pred = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml",
                                      str(R / "weights/sam2.1/sam2.1_hiera_large.pt"), device="cuda")
    for it in IDS:
        src = read(inp(it) / "src.mp4")
        vid = np.stack([np.asarray(Image.fromarray(f).resize((640, 360), Image.BILINEAR)) for f in src])
        dst = d / f"{it}_movers.npz"
        if not dst.exists():
            pr = {f"m{k}": {"box": v["box"], "frame": 11} for k, v in enumerate(reg[it]["movers"]) if v["box"]}
            res = T.run(pred, vid, pr) if pr else {}
            np.savez_compressed(dst, **{k: r["mask"] for k, r in res.items()},
                                names=np.array([v["name"] for v in reg[it]["movers"] if v["box"]]))
            print(it, "movers", list(pr), flush=True)
        rd = R / "runs/r51/tracks/orig" / f"r53_{it}__s0.npz"
        if it in ITEMS and not rd.exists():
            pr = {f"r{k}": {"box": b, "frame": 11} for k, b in enumerate(ITEMS[it]["rm_boxes"])}
            res = T.run(pred, vid, pr)
            m = np.zeros_like(res["r0"]["mask"])
            for r in res.values():
                m |= r["mask"]
            kb = np.zeros((360, 640), bool)        # VOID's affected region: the static key_box in every frame
            x0, y0, x1, y1 = ITEMS[it]["key_box"]
            kb[round(y0 * 360 / 544):round(y1 * 360 / 544), round(x0 * 640 / 960):round(x1 * 640 / 960)] = True
            key = np.repeat(np.packbits(kb.reshape(-1))[None], len(m), 0)
            np.savez_compressed(rd, removed__mask=m, key__mask=key)
            print(it, "removed", list(pr), flush=True)


def unpack(m):
    return np.unpackbits(m, axis=1)[:, :640 * 360].reshape(len(m), 360, 640).astype(bool)


def build():
    import cv2
    d = O / "region"
    rows = []
    for it in IDS:
        none, src = read(inp(it) / "none.mp4"), read(inp(it) / "src.mp4")
        z = np.load(d / f"{it}_movers.npz")
        keys = [k for k in z.files if k.startswith("m")]
        mv = np.zeros((96, 360, 640), bool)
        for k in keys:
            mv |= unpack(z[k])
        sweep = cv2.resize(mv[11:].any(0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        b = json.load(open(R / "runs/r49/items.json"))["P141rm"]["box"] if it == "P141rm" else ITEMS[it]["box"]
        sweep[b[1]:b[3], b[0]:b[2]] = True
        motion = cv2.dilate(sweep.astype(np.uint8), np.ones((49, 49), np.uint8)) > 0
        keep = ~motion
        Image.fromarray((keep * 255).astype(np.uint8)).save(d / f"{it}_keep.png")
        # amendment 2: inside the motion region the last source frame, with the removed objects' last-frame masks taken
        # from the edited frame; outside it the frozen edited frame (copying only the movers' masks left each mover twice)
        if it in ITEMS:
            rm = unpack(np.load(R / "runs/r51/tracks/orig" / f"r53_{it}__s0.npz")["removed__mask"])[95]
            rm = cv2.dilate(cv2.resize(rm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST),
                            np.ones((15, 15), np.uint8)) > 0
        else:
            rm = np.zeros((H, W), bool)
            rm[b[1]:b[3], b[0]:b[2]] = True
        end = np.where((motion & ~rm)[..., None], src[95], none[HOLD - 1])
        Image.fromarray(end).save(d / f"{it}_end.png")
        tint = none[HOLD - 1].copy()
        tint[keep] = (0.55 * tint[keep] + 0.45 * np.array([40, 90, 255])).astype(np.uint8)
        sm = lambda a: np.asarray(Image.fromarray(a).resize((480, 272)))  # noqa: E731
        rows.append(np.concatenate([sm(tint), sm(end), sm(src[95])], 1))
        print(it, "keep", round(float(keep.mean()), 3), "movers", list(z["names"]), flush=True)
    Image.fromarray(np.concatenate(rows, 0)).save(O / "region_check.jpg", quality=85)


if __name__ == "__main__":
    {"vlm": vlm, "track": track, "build": build}[sys.argv[1]]()
