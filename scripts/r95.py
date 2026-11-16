"""Round 95 (render fix). Failure videos showed two condition-video faults:
  1. ROSE leaves residue where the removed body was (a light disc on the toy_car floor, a smear where domino_1 was
     removed mid-fall), and the condition pins it into the output;
  2. the condition keeps every other body on its SOURCE path while the proxy moves it along the PREDICTED path, so H3
     blends two copies (translucent pink ball in ball_box after_impact, blobs by the toy car; SET has the same
     structure because its condition is the source).
Fix C2 (only none.mp4 changes; proxy, regions, prompts, seeds unchanged): from t_e on, the target and every body whose
predicted path leaves its source path (> 8 px at some frame) are removed from the condition with the static-camera
clean plate (per-pixel median of source frames where no tracked body covers the pixel); where the plate has fewer than
3 uncovered frames, ROSE (all bodies removed for deletes) or the old condition fills in.
  cond KIND SRC_INPUTS PRED_DIRS OUT   (cosmos25) -> OUT/<id>/{none.mp4 (new), src.mp4, prompt.txt, meta.json (copies)}
     KIND = DELETE | SET; PRED_DIRS comma-separated, first hit wins
  sheet OUT (cosmos25) -> OUT/sheet.jpg (old vs new condition at three frames, for inspection)"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
BM = R / "data/benchmarks/PCVE-RigidBench-full"
R93 = {"air_hockey_chain__edit_remove_middle_mallet", "ball_block__edit_remove_block",
       "ball_block__edit_remove_block_after_impact"}  # picnic remove_apple dropped, the r75 resolver grounded a static blanket item; the native track is the rolling apple


def load_case(i, kind):
    import r60
    if kind == "SET":
        import r85
        case, _ = r85.load85(r85.sets()[i])
        return case, None
    os.environ.pop("R93_EXTRA", None)
    if i in R93:
        os.environ["R93_EXTRA"] = "1"
    orc = json.load(open(R / "runs/r93/oracle.json"))
    e = dict(r60.manifest()[i])
    tgt = orc.get(i, {}).get("oracle")
    e["object_id"] = tgt
    case, _ = r60.load(e)
    os.environ.pop("R93_EXTRA", None)
    return case, tgt


def cond(kind, src_inputs, pred_dirs, out):
    import cv2
    import oracle_sprites as OS
    import r66
    import tracks as TR
    src_inputs, out = R / src_inputs, R / out
    out.mkdir(parents=True, exist_ok=True)
    rep = {}
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))  # pilot 2: 15 px let static bodies leak into the plate
    k61 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))  # pilot: 31 px left car fragments and ball rims
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for d in sorted(src_inputs.iterdir()):
        i = d.name
        o = out / i
        if (o / "none.mp4").exists() or not (d / "src.mp4").exists():
            continue
        pf = next((R / p / f"{i}.npz" for p in pred_dirs.split(",") if (R / p / f"{i}.npz").exists()), None)
        if pf is None:
            rep[i] = "no pred"
            continue
        case, tgt = load_case(i, kind)
        if case is None:
            rep[i] = "no case"
            continue
        e = case["e"]
        st = case["src_raw"]
        src, fps = r66.read(BM / e["source_video"])
        T = min(len(src), 96)
        src = src[:T]
        t_e = case["t_e"]
        pz = np.load(pf)
        # bodies to take out of the condition: the delete target + every body whose predicted path leaves its source path
        out_set = {tgt} if tgt else set()
        for n in st:
            if n in pz.files and n in case["inputs"]:
                u = TR.fill(case["inputs"][n]["uv"])[:T]
                p = pz[n][:T]
                dd = np.linalg.norm(np.nan_to_num(p[t_e:] - u[t_e:]), axis=1)
                if len(dd) and dd.max() > 8.0:
                    out_set.add(n)
        M = {n: np.stack([cv2.resize(st[n]["mask"][t].astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST)
                          for t in range(T)]) for n in st}
        cover = np.zeros((T, 720, 1280), bool)
        for n in st:
            for t in range(T):
                cover[t] |= cv2.dilate(M[n][t], k15) > 0
        plate = OS.clean_plate(src, cover)
        valid = (~cover).sum(0) >= 3
        old, _ = r66.read(d / "none.mp4")
        old = r66.rs(old[:T], 1280, 720)
        rall = None
        fa = R / "runs/r80/rose" / f"{i}__all.npz"
        if kind == "DELETE" and fa.exists():
            rall = r66.rs(np.load(fa)["v"][:T], 1280, 720)
        new = old.copy()
        # C2b: the renderer pins frames [0, hold) to this video and the evaluator starts tracking at frame 0, so bodies
        # that only MOVE differently stay in until hold (C2 removed them from t_e = 0: domino_2 PES 0.94 -> -0.17)
        hold = t_e
        hd = os.environ.get("R95_HOLD_DIR")
        if hd and (R / hd / f"{i}__f1_s42.npz").exists():
            hold = int(np.load(R / hd / f"{i}__f1_s42.npz")["pinned_frames"])
        for t in range(t_e, T):
            m = np.zeros((720, 1280), np.uint8)
            for n in out_set:
                if n in M and (n == tgt or t >= hold):
                    m |= M[n][t]
            if not m.any():
                continue
            m = cv2.dilate(m, k61)
            keep = np.zeros((720, 1280), np.uint8)  # pilot: never paint over a body that stays (domino_2 was cut)
            for n in M:
                if n not in out_set:
                    keep |= M[n][t]
            m[cv2.dilate(keep, k9) > 0] = 0
            a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4)[..., None]
            fill = np.where(valid[..., None], plate, rall[t] if rall is not None else old[t]).astype(np.float32)
            new[t] = (a * fill + (1 - a) * old[t].astype(np.float32)).round().clip(0, 255).astype(np.uint8)
        o.mkdir(parents=True, exist_ok=True)
        r66.write(o / "none.mp4", r66.rs(new, 960, 544), 24.0, "10")
        for g in ("src.mp4", "prompt.txt", "meta.json"):
            if (d / g).exists() and not (o / g).exists():
                shutil.copy(os.path.realpath(d / g), o / g)
        rep[i] = {"removed": sorted(out_set), "plate_valid": round(float(valid.mean()), 3)}
        print(i, rep[i], flush=True)
    json.dump(rep, open(out / "cond.json", "w"), indent=1)


def sheet(out, ids, old_dir):
    import cv2
    import r66
    out, old_dir = R / out, R / old_dir
    rows = []
    for i in ids.split(","):
        a, _ = r66.read(old_dir / i / "none.mp4")
        b, _ = r66.read(out / i / "none.mp4")
        meta = json.load(open(out / i / "meta.json"))
        for name, v in (("old cond", a), ("C2 cond", b)):
            row = []
            for t in (25, 55, 90):
                f = cv2.resize(v[min(t, len(v) - 1)], (640, 360))
                cv2.putText(f, f"{name} t{t} {i[:34]} te{meta.get('t_e')}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                row.append(f)
            rows.append(np.concatenate(row, 1))
    cv2.imwrite(str(out / "sheet.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print("sheet", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cond":
        cond(*sys.argv[2:6])
    else:
        sheet(*sys.argv[2:5])
