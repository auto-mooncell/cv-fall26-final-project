"""Round 113 (the held-out ADD losses are a design problem): the F4 planner for ADD, replacing the learned
2D track model D4g (whose composite froze toppling dominoes, pasted falling-domino sprites as crosses, and left an added
ball resting on a slope). Same inputs as round 70 / 103: the source's tracks + the inserted object N cut from the GT
frame t_e (oracle insertion, declared). The planner sees six keyframes of the PASTE video (N placed, static), a grid,
measured positions / kinematics of the original objects and N's placement; answers per object "unchanged" /
["from", f, k] / ["path", waypoints] (for N: "unchanged" = stays where placed; path starts at its placement).
  dump  -> runs/r113/ask/aNNN/{keys_grid.jpg, prompt.txt}   (anonymous ids, shuffled; map in runs/r113/map.json)
  score -> runs/r113/pred/<case>.npz + runs/r113/track.json (track-PES vs D4g per group O7 / R22 / G16)"""
import os
os.environ.setdefault("CR_MAX_FRAC", "0.12")
os.environ.setdefault("R96_V2", "1")
import json, random, shutil, sys
from pathlib import Path
import numpy as np

R = Path("/path/to/project")
sys.path[:0] = [str(R / "scripts"), str(R / "src")]
import eval_pcve_paste as E  # noqa: E402
E.EVAL = R / "runs/r70/eval_root"
import tracks as TR  # noqa: E402
GROUND = os.environ.get("R113_GROUND") == "1"  # round 113b: measured floor-contact lines
O = R / ("runs/r113b" if GROUND else "runs/r113")

PROMPT4A = """You are predicting the physical consequence of adding an object to a simulated video.
The image shows six frames of the ORIGINAL video in time order (frame numbers at the top left), with a coordinate grid
in image pixels (the full frame is 1280 x 720; x to the right, y downwards; grid lines every 100 px, labelled).
Every tracked object is circled and labelled with a letter. The NEW object N is pasted where it is placed; it does not
exist in the original video, so in these frames it never moves and nothing reacts to it.
Edit instruction: "{instr}"
Object N is added from frame {te} on, with its centre at about ({nx}, {ny}); nothing else in the scene changes.

For every labelled object ({labels}), predict where it is in the EDITED video. Choose for each object one of:
- "unchanged": an original object moves exactly as in the original video; N stays exactly where it was placed.
- ["from", f, k] (original objects only): as in the original until frame f, then along the SAME path, covering k times
  the original distance from frame f on (k = 0 stops it at frame f). Use this only when the path itself does not change.
- ["path", [[f1, x1, y1], [f2, x2, y2], ...]]: as in the original (N: at its placement) until frame f1, then through
  these image positions (object centre, pixels) at these frames, moving in straight lines between them, and staying at
  the last one. Use this whenever the path changes shape: it is blocked, rebounds, is pushed, falls, rolls down a slope,
  stops somewhere else, or leaves the frame (then give a last waypoint outside 0..1280 x 0..720). A resting object must
  rest on a surface (the floor, a table, a ramp), never in mid-air; give enough waypoints to show each bounce.
Reason physically. N is a real rigid object with weight: if it is not resting stably (on a slope, in mid-air, tipping)
it moves by itself; objects that reach it collide with it (they are blocked, bounce off or push it), and so on along
any chain of contacts. An original object that never interacts with N, directly or through a chain of contacts, is
"unchanged". Frames are integers from {te} to 95.
Answer with a JSON object only, as the last line, for example:
{{"A": "unchanged", "B": ["from", 12, 0.5], "N": ["path", [[20, 640, 300], [30, 650, 420]]]}}"""

COL = [(255, 64, 64), (64, 160, 255), (64, 220, 64), (255, 200, 0), (220, 64, 255), (0, 220, 220), (255, 128, 0)]


def cases():
    import r103
    return r103.cases()


def labels_of(case):
    names = [n for n in case["inputs"] if n != TR.INS]
    return {n: chr(65 + k) for k, n in enumerate(names)}


def dump():
    import cv2
    import r96, r106
    from PIL import Image, ImageDraw, ImageFont
    font = None
    for fp in ("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, 56)
            break
    if font is None:
        font = ImageFont.load_default(size=56)
    cs = cases()
    ids = sorted(cs)
    random.Random(1132 if GROUND else 1131).shuffle(ids)
    mp = {}
    if (O / "ask").exists():
        shutil.rmtree(O / "ask")
    for k, i in enumerate(ids):
        e = cs[i]
        case = TR.load_case(e)
        T, t_e = case["T"], case["t_e"]
        lab = labels_of(case)
        ins = case["inputs"][TR.INS]
        nx, ny = float(ins["c"][0]), float(ins["c"][1])
        nr = float(ins["r"])
        ks = np.round(np.linspace(max(t_e - 2, 0), T - 1, 6)).astype(int)
        tiles = []
        for t in ks:
            im = Image.fromarray(case["paste"][min(t, len(case["paste"]) - 1)]).convert("RGB")
            dr = ImageDraw.Draw(im)
            items = [(n, TR.fill(case["inputs"][n]["uv"])[t], case["inputs"][n]["r"], lab[n], COL[j % len(COL)]) for j, n in enumerate(lab)]
            if t >= t_e:
                items.append((TR.INS, np.array([nx, ny]), nr, "N", (255, 255, 255)))
            for n, uv, r, L, col in items:
                if np.isnan(uv[0]):
                    continue
                dr.ellipse([uv[0] - r, uv[1] - r, uv[0] + r, uv[1] + r], outline=col, width=4)
                tx, ty = uv[0] + r + 6, uv[1] - r - 10
                dr.rectangle([tx - 4, ty - 2, tx + 46, ty + 62], fill=(0, 0, 0))
                dr.text((tx, ty), L, fill=col, font=font)
            dr.rectangle([0, 0, 330, 70], fill=(0, 0, 0))
            dr.text((8, 4), f"frame {t}", fill=(255, 255, 255), font=font)
            tiles.append(np.asarray(im.resize((640, 360))))
        grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
        q = f"a{k:03d}"
        mp[q] = i
        bd = O / "ask" / q
        bd.mkdir(parents=True)
        Image.fromarray(grid).save(bd / "keys.jpg", quality=88)
        r106.grid(bd / "keys.jpg", bd / "keys_grid.jpg")
        (bd / "keys.jpg").unlink()
        b = {"labels": lab, "keyframes": [int(x) for x in ks]}
        pos = r106.positions(case, b) + f"\n- N (new): placed at frame {t_e} at ({nx:.0f}, {ny:.0f}), radius about {nr:.0f} px."
        if GROUND:
            pos += "\n\n" + ground_text(case, lab, ks, t_e)
        try:
            kin = r96.kin_text(case, lab)
        except Exception as ex:  # kinematics are a convenience; positions are always given
            kin = ""
            print("kin failed", i, ex, flush=True)
        pr = PROMPT4A.format(instr=e["prompts"]["quantitative"]["en"], te=t_e, nx=f"{nx:.0f}", ny=f"{ny:.0f}",
                             labels=", ".join(list(lab.values()) + ["N"]))
        (bd / "prompt.txt").write_text(pos + "\n\n" + kin + "\n\n" + pr)
        json.dump({"labels": lab, "t_e": t_e, "keyframes": [int(x) for x in ks]}, open(O / "ask_meta_" / f"{i}.json", "w")) if (O / "ask_meta_").exists() else None
        print(q, i, lab, flush=True)
    json.dump(mp, open(O / "map.json", "w"), indent=1)


def ground_text(case, lab, ks, t_e):
    """per object and keyframe: lowest visible mask pixel (where it touches the floor if it rests on it) and the
    horizontal extent of its bottom 15 % (its footprint's front edge), in 1280 x 720 image pixels"""
    import cv2
    st = case["src_raw"]
    def geom(m):
        m = np.asarray(m).astype(np.uint8)
        if m.shape != (720, 1280):
            m = cv2.resize(m, (1280, 720), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.nonzero(m)
        if len(ys) < 20:
            return None
        y0, y1 = ys.min(), ys.max()
        band = ys >= y1 - 0.15 * (y1 - y0 + 1)
        return int(y0), int(y1), int(xs[band].min()), int(xs[band].max())
    lines = ["Measured floor contact (from the object masks, image pixels 1280 x 720): for each object at the keyframes, "
             "its lowest visible pixel y (where it touches the floor or table when it rests on it), the x range of its "
             "bottom edge, and its top y. On a flat floor seen from this camera, a larger contact y means closer to the "
             "camera; two objects on the same floor can only collide if their contact lines are at about the same y "
             "where their paths cross (a ball passing at a clearly different contact y passes in front of or behind)."]
    for n, L in lab.items():
        if n not in st:
            continue
        parts = []
        for t in ks:
            g = geom(st[n]["mask"][min(t, len(st[n]["mask"]) - 1)])
            parts.append(f"f{t} contact y {g[1]}, x {g[2]}-{g[3]}, top y {g[0]}" if g else f"f{t} not visible")
        lines.append(f"- {L}: " + "; ".join(parts))
    g = geom(case["inputs"][TR.INS]["mask"])
    if g:
        lines.append(f"- N (new, from frame {t_e} on, as placed): contact y {g[1]}, x {g[2]}-{g[3]}, top y {g[0]}")
    return "\n".join(lines)


def plan(case, ans):
    import r106
    T, t_e = case["T"], case["t_e"]
    lab = labels_of(case)
    pred = r106.plan_pred(case, {"labels": lab}, ans, T)
    c = case["inputs"][TR.INS]["c"].astype(np.float64)
    p = ans.get("N", "unchanged")
    out = np.full((T, 2), np.nan)
    out[t_e:] = c
    if isinstance(p, list) and p and p[0] == "path" and len(p) > 1 and p[1]:
        wp = sorted([w for w in p[1] if isinstance(w, (list, tuple)) and len(w) == 3], key=lambda w: w[0])
        if wp:
            f1 = int(max(t_e, min(T - 1, wp[0][0])))
            fs = np.array([t_e] + [max(w[0], t_e) for w in wp], float)
            xs = np.array([c[0]] + [w[1] for w in wp], float)
            ys = np.array([c[1]] + [w[2] for w in wp], float)
            for t in range(t_e, T):
                out[t] = (np.interp(t, fs, xs), np.interp(t, fs, ys))
            if (xs[-1] < 0) | (xs[-1] > 1280) | (ys[-1] < 0) | (ys[-1] > 720):
                out[min(int(fs[-1]), T):] = np.nan
    pred[TR.INS] = out.astype(np.float32)
    return pred


def score():
    mp = json.load(open(O / "map.json"))
    cs = cases()
    tr70 = json.load(open(R / "runs/r70/track.json")) if (R / "runs/r70/track.json").exists() else {}
    (O / "pred").mkdir(exist_ok=True)
    res = {}
    for q, i in mp.items():
        f = O / "answers" / f"{q}.json"
        if not f.exists():
            continue
        e = cs[i]
        case = TR.load_case(e, video=True)
        pred = plan(case, json.load(open(f)))
        np.savez_compressed(O / "pred" / f"{i}.npz", **{k: v for k, v in pred.items()})
        g = e.get("r70_group") or ("R22" if "r70add" in e["case_id"] else "G16" if "r70g" in e["case_id"] else "O7")
        k70 = f"{e['scene']}/{e['case_id']}"
        d4 = [tr70.get(k70, {}).get(f"trk_d4g_s{s}_track_pes") for s in range(3)]
        d4 = [x for x in d4 if x is not None]
        res[i] = {"group": g, "tpes": round(TR.track_pes(pred, case), 3), "d4g": round(float(np.mean(d4)), 3) if d4 else None}
    json.dump(res, open(O / "track.json", "w"), indent=1)
    for g in ("O7", "R22", "G16", "ALL"):
        v = [r for r in res.values() if g == "ALL" or r["group"] == g]
        if v:
            a = np.mean([r["tpes"] for r in v])
            d = [r["d4g"] for r in v if r["d4g"] is not None]
            print(f"{g:4s} n {len(v):2d} F4-A track-PES {a:.3f}  D4g {np.mean(d) if d else float('nan'):.3f}")


if __name__ == "__main__":
    O.mkdir(parents=True, exist_ok=True)
    {"dump": dump, "score": score}[sys.argv[1]]()
