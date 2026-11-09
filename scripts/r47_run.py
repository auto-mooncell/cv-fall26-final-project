"""Round 47: measured contact decision for inserts (option A). Pre-registration in RESEARCH.md round 47.
Items: the 10 round-45 and 8 round-46 inserts (on / off path known by construction).
  contact (cosmos25): contact module on the ORIGINAL window -> runs/r47/contact.json + sheet runs/r47/contact_<k>.jpg
  pred    (cosmos25): PF4 = Qwen3.5-27B given the measured fact -> runs/r47/pred.json
  texts   (no GPU):   blind sheet PF4 vs PF3 (round 45 / 46 texts) -> runs/r47/texts_blind.md + texts_key.json
  inputs  (no GPU):   runs/r47/inputs_{S,PF4,O}/<it> for H3 f3 (stage B)
Contact rule (fixed before computing):
  moving pixels per frame k = 12..95: |frame - window median| > 30, eroded, components >= 60 px;
  region = the added object's mask (hull where rounds 45 / 46 hulled) dilated 3 px; y_add = its lowest row;
  the moving blob at k = moving components touching the region (overlap >= 20 px);
  falling at k: its bottom moved down by more than max(4, |dx of its centre|) since k - 1 (blob near the same place);
  contact at k: overlap >= 20 px, not falling, |bottom - y_add| <= max(8, 0.3 * blob height);
  first contact frame -> time after the edit (k - 11) / 24 s.
Usage: python r47_run.py contact|pred|texts|inputs"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
O = R / "runs/r47"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402  (read)
import r38_run as R38  # noqa: E402  (WIN, FACT)
import r44i_insert as I44  # noqa: E402  (hull_mask)
import r45_run as R45  # noqa: E402  (ITEMS, outline)
import r46_run as R46  # noqa: E402  (ITEMS, added_mask, moving, MOVER45)


def items():
    """it -> dict(dir, side, state, words, O, mover, src_mp4)"""
    out = {}
    for it, (c, side, _, _, state, words, exp) in R45.ITEMS.items():
        out[it] = dict(dir=R / "runs/r45/edit" / it, side=side, state=state, words=words, O=exp,
                       mover=R46.MOVER45[it], src=R / "runs/r44/src" / c / "src.mp4", hull=it == "P3off")
    for it, v in R46.ITEMS.items():
        out[it] = dict(dir=R46.O / "edit" / it, side=v["side"], state=v["state"], words=v["words"], O=v["O"],
                       mover=v["mover"], src=R46.O / "src" / v["scene"] / "src.mp4", hull=False)
    return out


def blobs(mv, reg):
    """moving mask, region -> (union of the components touching reg, overlap px)"""
    from scipy import ndimage
    lab, n = ndimage.label(mv)
    ids = np.unique(lab[reg & mv])
    ids = ids[ids > 0]
    b = np.isin(lab, ids)
    return b, int((b & reg).sum())


def contact():
    O.mkdir(parents=True, exist_ok=True)
    res, tiles = {}, []
    for it, v in items().items():
        d = v["dir"]
        fv = np.load(d / "src.npy")
        m = R46.added_mask(d)
        if v["hull"]:
            m = I44.hull_mask(m)
        reg = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))) > 0
        ys, xs = np.nonzero(m)
        y_add = int(ys.max())
        bg = np.median(fv[::2].astype(np.float32), 0)
        prev, rows, hit = None, [], None
        for k in range(12, 96):
            mv = R46.moving(fv[k], bg)
            b, ov = blobs(mv, reg)
            if ov < 20:
                prev = None
                continue
            by, bx = np.nonzero(b)
            bot, xc, h = int(by.max()), float(bx.mean()), int(by.max() - by.min() + 1)
            falling = prev is not None and (bot - prev[0]) > max(4, abs(xc - prev[1]))
            near = abs(bot - y_add) <= max(8, 0.3 * h)
            rows.append([k, ov, bot, round(xc, 1), h, bool(falling), bool(near)])
            if hit is None and not falling and near:
                hit = k
            prev = (bot, xc)
        res[it] = {"side": v["side"], "y_add": y_add, "contact": hit is not None, "k": hit,
                   "t_s": None if hit is None else round((hit - 11) / 24, 2), "frames": rows}
        ok = (hit is not None) == (v["side"] == "on")
        print(it, v["side"], "contact", hit is not None, "k", hit, "y_add", y_add, "OK" if ok else "WRONG",
              "| overlap frames", [(r[0], r[2], r[5], r[6]) for r in rows][:8], flush=True)
        k = hit if hit is not None else (rows[0][0] if rows else 20)
        f = R45.outline(fv[k], m)
        cr = (max(0, xs.min() - 140), max(0, ys.min() - 90), min(960, xs.max() + 140), min(544, ys.max() + 90))
        t = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(np.load(d / "none.npy")[11]).resize((480, 272))),
                                            np.asarray(Image.fromarray(f).crop(cr).resize((480, 272)))], 1))
        ImageDraw.Draw(t).text((4, 4), f"{it} {v['side']}: contact={hit is not None} k={k} {'OK' if ok else 'WRONG'}",
                               fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    json.dump(res, open(O / "contact.json", "w"), indent=1)
    for j in range(0, len(tiles), 6):
        Image.fromarray(np.concatenate(tiles[j:j + 6], 0)).save(O / f"contact_{j // 6}.jpg", quality=85)
    n = sum(r["contact"] == (r["side"] == "on") for r in res.values())
    print("contact module right on", n, "/", len(res))


QPF4 = ("The first 6 images are frames, in time order, from the first 0.5 seconds of an edited video filmed by a fixed "
        "camera. Scene (after the edit): {scene}\nThe user ADDED an object at this moment: {edit}. This object was NOT in "
        "the original video.\nThe next 8 images show what happened in the ORIGINAL video, without the added object, "
        "during the following 3.5 seconds.\n"
        "Measured from the original video (this is reliable; do not re-judge it): {fact}\n"
        "Answer in two short steps.\n"
        "Step 1 (original): which object moved in the original video, along which path, and where did it end up?\n"
        "Step 2: write 'Prediction:' followed by 1-2 plain sentences describing only what physically happens in the EDITED "
        "video in the next 3.5 seconds, using the measured fact. If the moving object reaches the added object, compare "
        "their sizes and weights to decide whether it stops, bounces back, lands on top of it or pushes it, and say what "
        "happens afterwards (anything it reached later in the original is not reached if it is stopped). If it does not "
        "reach it, everything happens as in the original video and the added object is not touched. Do not mention the "
        "edit, the original video or the measurement.")
FACT_YES = ("the {mover} reaches the exact place where the added object now stands about {t:.1f} s after this moment, "
            "so in the edited video it runs into the added object there.")
FACT_NO = "the {mover} never reaches the place where the added object now stands, so it does not touch the added object."


def pred():
    import r31_predict as P
    vlm = P.VLM("qwen35")
    ct = json.load(open(O / "contact.json"))
    f = O / "pred.json"
    out = json.load(open(f)) if f.exists() else {}
    sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
    for it, v in items().items():
        if "PF4" in out.get(it, {}):
            continue
        c = ct[it]
        fact = FACT_YES.format(mover=v["mover"], t=max(c["t_s"], 0.1)) if c["contact"] else FACT_NO.format(mover=v["mover"])
        ed, fv = R37.read(v["dir"] / "none.mp4"), np.load(v["dir"] / "src.npy")
        win = [sz(ed[j]) for j in R38.WIN]
        fact_fr = [sz(fv[min(j, len(fv) - 1)]) for j in R38.FACT]
        out[it] = {"fact": fact, "PF4": vlm.ask(win + fact_fr, QPF4.format(scene=v["state"], edit=v["words"], fact=fact),
                                                max_new=600)}
        json.dump(out, open(f, "w"), indent=1)
        print(it, json.dumps(out[it])[:400], flush=True)
    print("pred done")


def texts():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    old = {**{k: v["PF3"] for k, v in json.load(open(R / "runs/r45/pred.json")).items()},
           **{k: v["PF3"] for k, v in json.load(open(R46.O / "pred.json")).items()}}
    rng = random.Random(47)
    key, lines = {}, ["# Round 47 blind text sheet: label each prediction ok / partial / no against the expected outcome", ""]
    for it, v in items().items():
        arms = ["PF4", "PF3"]
        rng.shuffle(arms)
        key[it] = {"X": arms[0], "Y": arms[1]}
        tx = {"PF4": pr[it]["PF4"], "PF3": old[it]}
        lines += [f"## {it}", f"expected: {v['O']}", f"- X: {C.clean(tx[arms[0]])}", f"- Y: {C.clean(tx[arms[1]])}", ""]
    (O / "texts_blind.md").write_text("\n".join(lines))
    json.dump(key, open(O / "texts_key.json", "w"), indent=1)
    print("texts done")


def inputs():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    for arm in ("S", "PF4", "O"):
        for it, v in items().items():
            d = O / f"inputs_{arm}" / it
            d.mkdir(parents=True, exist_ok=True)
            for fn, p in (("none.mp4", v["dir"] / "none.mp4"), ("src.mp4", v["src"])):
                if not (d / fn).exists():
                    os.symlink(p.resolve(), d / fn)
            tail = {"S": "", "PF4": " " + C.clean(pr[it]["PF4"]), "O": " " + v["O"]}[arm]
            (d / "prompt.txt").write_text(v["state"] + tail)
            json.dump({"pair": it, "t_e": 8, "frames": 96, "arm": f"r47 {arm}", "kind": f"insert-{v['side']}"},
                      open(d / "meta.json", "w"))
    print("inputs done")


if __name__ == "__main__":
    {"contact": contact, "pred": pred, "texts": texts, "inputs": inputs}[sys.argv[1]]()
