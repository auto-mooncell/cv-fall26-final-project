"""Round 69 blind sheets for the new sets (pre-registered), plus their judge clip lists.
  rm   set R: per removal edit a full sheet (ORIGINAL, INPUT, A-E = L, MM, EE, K, N shuffled with rng 6969, 8 frames each,
       expected outcome in the footer; r40_strips.row) and a zoom sheet (300x200 crop centred on the removed object's
       frame-11 box, frames 11, 20, 28, 36, 44, 52, 60, 72, 84, 95; header 16 px).
       -> runs/r69/rm/blind/{sheet,zoom}_<it>.jpg, key runs/r69/rm/blind_key.json, runs/r69/rm/blind/expect.txt
  add  set A: per video the round-58g sheet (12 frames linspace 0..80 in two halves, full + zoom on the 58f-style track
       box), rows src + CF, K, N shuffled with rng 6970; the 30 round-58f videos (CF from runs/r58g, K from runs/r58f) and
       the 34 new ones (runs/r69/add) in one sorted order. -> runs/r69/add/blind69A/<nn>.jpg, key blind69A/key.json
  judge rm|add  -> runs/r69/judge/clips/r69R.json | r69A.json (labels filled later by r69_score from the label files)
Usage (cosmos25 + cv headless): python r69_sheets.py rm|add|judge SET"""
import json
import random
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
RM, AD = R / "runs/r69/rm", R / "runs/r69/add"
F58, G58 = R / "runs/r58f", R / "runs/r58g"


def read(p):
    import av
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def rm_items():
    return {k: v for k, v in json.load(open(RM / "items.json")).items() if not v.get("dropped")}


RM_ARMS = {"L": lambda it: RM / "h3_L" / f"{it}__f3_s42.npz", "MM": lambda it: RM / "minimax" / f"r69_{it}__s42.npz",
           "EE": lambda it: RM / "effecterase" / f"r69_{it}__s42.npz", "K": lambda it: RM / "kiwi" / f"r69_{it}__s42.npz"}
ZK = (11, 20, 28, 36, 44, 52, 60, 72, 84, 95)


def rm():
    import r40_strips as S
    its = rm_items()
    kp = RM / "blind_key.json"
    rng = random.Random(6969)
    key = {}
    for it in sorted(its):
        arms = ["L", "MM", "EE", "K", "N"]
        rng.shuffle(arms)
        key[it] = {chr(65 + j): a for j, a in enumerate(arms)}
    if kp.exists():
        assert json.load(open(kp)) == key, "key changed"
    json.dump(key, open(kp, "w"), indent=1)
    (RM / "blind").mkdir(exist_ok=True)
    exp = []
    for it in sorted(its):
        v = its[it]
        if not all(RM_ARMS[a](it).exists() for a in RM_ARMS):
            print("skip (clips missing)", it, flush=True)
            continue
        src = read(R / v["src"] / "src.mp4")
        none = np.load(RM / "edit" / it / "none.npy")
        vids = {"N": src}
        for a, p in RM_ARMS.items():
            vids[a] = np.load(p(it))["gen"]
        rows = [S.row(src, f"{it} ORIGINAL"), S.row(none, f"{it} INPUT ({v['side']})")]
        for L in sorted(key[it]):
            rows.append(S.row(vids[key[it][L]], L))
        t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill("expected: " + v["O"], 260), fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(RM / "blind" / f"sheet_{it}.jpg", quality=80)
        b = v["box"]
        cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
        x0, y0 = int(np.clip(cx - 150, 0, 960 - 300)), int(np.clip(cy - 100, 0, 544 - 200))

        def zrow(fv, lab):
            im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(fv[min(k, len(fv) - 1)]).resize((960, 544)))
                                                 [y0:y0 + 200, x0:x0 + 300] for k in ZK], 1))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
            d.text((3, 2), lab, fill=(255, 255, 0))
            return np.asarray(im)
        zr = [zrow(src, f"{it} ORIGINAL"), zrow(none, "INPUT")] + [zrow(vids[key[it][L]], L) for L in sorted(key[it])]
        hdr = Image.new("RGB", (zr[0].shape[1], 16), (20, 20, 20))
        ImageDraw.Draw(hdr).text((4, 2), "frames " + " ".join(map(str, ZK)), fill=(0, 255, 255))
        Image.fromarray(np.concatenate([np.asarray(hdr)] + zr, 0)).save(RM / "blind" / f"zoom_{it}.jpg", quality=85)
        exp.append(f"{it} [{v['side']}-removal] {v['words']} -> {v['O']}")
        print("sheet", it, flush=True)
    (RM / "blind" / "expect.txt").write_text("\n".join(exp) + "\n")


def add_videos():
    old = json.load(open(F58 / "items.json"))
    new = json.load(open(AD / "items.json"))
    vids = {}
    for v, it in old.items():
        vids[v] = dict(it, base=str(F58), CF=str(G58 / "CF" / f"{v}.npz"), K=str(F58 / "K" / f"{v}.npz"), old=True)
    for v, it in new.items():
        vids[v] = dict(it, base=str(AD), CF=str(AD / "CF" / f"{v}.npz"), K=str(AD / "K" / f"{v}.npz"), old=False)
    return dict(sorted(vids.items()))


def zbox(base, vid, W=960, H=544):
    z = np.load(Path(base) / "tracks" / f"{vid}.npz")["mask"]
    m = np.unpackbits(z, axis=1)[:, :640 * 360].reshape(len(z), 360, 640).astype(bool)
    ys, xs = np.nonzero(m.any(0))
    sx, sy = W / 640, H / 360
    if len(xs):
        bx0, bx1, by0, by1 = xs.min() * sx, (xs.max() + 1) * sx, ys.min() * sy, (ys.max() + 1) * sy
    else:
        bx0, by0, bx1, by1 = 0, 0, W, H
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    w = min(W, max((bx1 - bx0) * 1.6, (by1 - by0) * 1.6 * W / H, 160))
    h = w * H / W
    x0, y0 = int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - h / 2, 0, H - h))
    return x0, y0, min(W, int(x0 + w)), min(H, int(y0 + h))


def add():
    FR = np.round(np.linspace(0, 80, 12)).astype(int)
    TW, TH = 240, 136
    D = AD / "blind69A"
    D.mkdir(exist_ok=True)
    vids = add_videos()
    rng = random.Random(6970)
    key = {}
    for vid in vids:
        order = ["CF", "K", "N"]
        rng.shuffle(order)
        key[vid] = order
    kp = D / "key.json"
    if kp.exists():
        assert json.load(open(kp)) == key, "key changed"
    missing = [v for v, it in vids.items() if not (Path(it["CF"]).exists() and Path(it["K"]).exists())]
    assert not missing, ("clips missing", missing)
    for n, (vid, it) in enumerate(vids.items()):
        x0, y0, x1, y1 = zbox(it["base"], vid)
        src = np.load(Path(it["base"]) / "src" / f"{vid}.npy")
        arm = {"N": src, "CF": np.load(it["CF"])["gen"], "K": np.load(it["K"])["gen"]}
        rows = [("src", src)] + [(str(i + 1), arm[a]) for i, a in enumerate(key[vid])]
        blocks = []
        for half in (FR[:6], FR[6:]):
            full = [np.concatenate([np.asarray(Image.fromarray(v[i]).resize((TW, TH), Image.BILINEAR)) for i in half], 1)
                    for _, v in rows]
            zoom = [np.concatenate([np.asarray(Image.fromarray(v[i][y0:y1, x0:x1]).resize((TW, TH), Image.BICUBIC))
                                    for i in half], 1) for _, v in rows]
            blocks += [np.concatenate(full, 0), np.concatenate(zoom, 0)]
        sep = np.full((8, TW * 6, 3), 255, np.uint8)
        img = np.concatenate([np.full((20, TW * 6, 3), 0, np.uint8)] + sum([[b, sep] for b in blocks], [])[:-1], 0)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.text((4, 4), f"{n:02d} {it['prompt'][:150]}   frames {list(FR[:6])} / {list(FR[6:])}", fill=(255, 255, 0))
        y = 20
        for b in range(4):
            for r, (lab, _) in enumerate(rows):
                dr.rectangle([0, y + r * TH, 34, y + r * TH + 18], fill=(0, 0, 0))
                dr.text((3, y + r * TH + 3), lab, fill=(255, 255, 0))
            y += len(rows) * TH + 8
        im.save(D / f"{n:02d}.jpg", quality=88)
        print(n, vid, flush=True)
    json.dump(key, open(kp, "w"), indent=1)


def judge():
    import r69_judge as J
    st = sys.argv[2]
    (J.O / ("clips" + J.SUF)).mkdir(parents=True, exist_ok=True)
    if st == "r69R":
        its = rm_items()
        key = json.load(open(RM / "blind_key.json"))
        lab = {k: v for k, v in key.items() if (RM / "blind" / f"sheet_{k}.jpg").exists()}
        tf = lambda it: (f"(at frame 11) {its[it]['words']}.", its[it]["O"], J.SIDE[its[it]["side"]])  # noqa: E731
        out = J.letter_set(st, RM / "blind", RM / "blind_key.json", {k: {L: None for L in v} for k, v in lab.items()},
                           tf, J.CONS)
        out = [c for c in out if c["row"] != "NULL"]   # N is the null row inside the sheet
    else:
        vids = add_videos()
        its = {v: it for v, it in vids.items()}
        out = J.block_set(st, AD / "blind69A", AD / "blind69A/key.json", {}, lambda v: (*J.app_text(its[v]["prompt"]), ""),
                          J.APP58G, nblk=4, head=20,
                          desc=["full frames, first half of the clip", "zoom on the object's region, first half",
                                "full frames, second half", "zoom on the object's region, second half"])
        out = [c for c in out if c["row"] != "NULL"]
    json.dump(out, open(J.O / ("clips" + J.SUF) / f"{st}.json", "w"), indent=0)
    print(st, len(out))


if __name__ == "__main__":
    {"rm": rm, "add": add, "judge": judge}[sys.argv[1]]()
