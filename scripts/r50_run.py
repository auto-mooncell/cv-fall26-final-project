"""Round 50a: the full round-49 layer under camera motion (pre-registration in RESEARCH.md round 50). Same routing and
modules as r49_run; the one change is camera-motion compensation (scripts/r50_stab.py): the frame-11 edit is carried
into the other frames by the estimated similarity H[k] (11 -> k) instead of being pasted at a fixed position, and the
contact module runs on frames stabilised into frame-11 coordinates.
  frames (cosmos25 + cv headless):  runs/r50/edit/<it>/{src.npy, H.npy}
  edit (artref312):     removals, Qwen on frame 11 (round 44) -> then `rewarp`
  cands [IT..] / pick IT SEED (artref312 / cosmos25): inserts (round 44i) -> pick then `rewarp IT`
  rewarp [IT..] (cosmos25 + cv): none.npy = frame-11 edit warped into every frame
  write / contact / pred / texts / inputs: as round 49 (contact on stabilised frames)"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
O = R / "runs/r50"
sys.path.insert(0, str(R / "scripts"))
import r44_run as R44  # noqa: E402
import r48_run as R48  # noqa: E402

ITEMS = json.load(open(O / "items.json"))
REM = {k: v for k, v in ITEMS.items() if v["kind"] == "remove"}
INS = {k: v for k, v in ITEMS.items() if v["kind"] == "insert"}
SEED = {}

R44.O, R44.SEED, R44.MASKTOP, R44.DROP = O, SEED, {}, set()
R44.ITEMS = {k: (v["side"], v["box"], v["qwen"], v["state"], v["words"], v["O"]) for k, v in REM.items()}
R44.src = lambda it: R / ITEMS[it]["src"] / "src.mp4"
R48.O, R48.ITEMS = O, INS


def frames():
    import r50_stab as ST
    for it, v in ITEMS.items():
        d = O / "edit" / it
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "src.npy").exists():
            np.save(d / "src.npy", R44.R37.read(R / v["src"] / "src.mp4"))
        if not (d / "H.npy").exists():
            np.save(d / "H.npy", ST.camera(np.load(d / "src.npy")))
    print("frames done")


def m11(it):
    v = ITEMS[it]
    d = O / "edit" / it
    if v["kind"] == "remove":
        return R44.mask_for(it, v["box"])
    ins = json.load(open(d / "insert.json"))
    X0, Y0, cw, ch = ins["crop"]
    m = np.zeros((544, 960, 1), np.float32)
    m[Y0:Y0 + ch, X0:X0 + cw] = np.asarray(Image.open(O / "ins" / it / f"s{ins['seed']}" / "mask.png"),
                                          np.float32)[..., None] / 255.0
    return m


def rewarp():
    import r50_stab as ST
    for it in sys.argv[2:] or list(ITEMS):
        d = O / "edit" / it
        if not (d / "none.npy").exists():
            print("skip (no edit yet)", it)
            continue
        src, none = np.load(d / "src.npy"), np.load(d / "none.npy")
        if (d / "none11_static.npy").exists():
            ed11 = np.load(d / "none11_static.npy")
        else:
            ed11 = none[11]
            np.save(d / "none11_static.npy", ed11)
        np.save(d / "none.npy", ST.warp_paste(src, ed11, m11(it), np.load(d / "H.npy")))
        print("rewarp", it, flush=True)


def write():
    import r36_inputs as I
    tiles = []
    for it, v in ITEMS.items():
        d = O / "edit" / it
        none, s = np.load(d / "none.npy"), np.load(d / "src.npy")
        I.write(d / "none.mp4", none)
        t = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(f).resize((320, 181)))
                                            for f in (s[0], none[0], s[6], none[6], s[11], none[11])], 1))
        ImageDraw.Draw(t).text((4, 4), f"{it} {v['kind']} {v['side']}: original / edited at frames 0, 6, 11",
                               fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    for j in range(0, len(tiles), 5):
        Image.fromarray(np.concatenate(tiles[j:j + 5], 0)).save(O / f"edit_check_{j // 5}.jpg", quality=85)
    print("write done")


def contact():
    """round-47 contact rule (R48.contact) on frames stabilised into frame-11 coordinates"""
    import r50_stab as ST
    real_load = np.load

    def load(p, *a, **k):
        p = Path(p)
        if p.name == "src.npy" and p.parent.parent == O / "edit":
            st, ok = ST.stabilize(real_load(p), real_load(p.parent / "H.npy"))
            # pixels outside the camera's view at frame k (border fill) must not count as motion: replace them by the
            # per-pixel median over the frames that do see them (amendment 11-10, after IB5off's false contact)
            med = np.nanmedian(np.where(ok[..., None], st.astype(np.float32), np.nan), 0)
            med = np.where(np.isnan(med), np.median(st, 0), med)
            st = np.where(ok[..., None], st, med[None].round().astype(np.uint8))
            return st
        return real_load(p, *a, **k)
    np.load = load
    try:
        R48.contact()
    finally:
        np.load = real_load


def pred():
    R44.pred()
    R48.pred()
    print("pred done (both routes)")


def layer_text(pr, it):
    return pr[it]["PF2"] if ITEMS[it]["kind"] == "remove" else pr[it]["PF4"]


def texts():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    lines = ["# Round 50a text sheet: layer text (PF2 for removals, PF4 for inserts) vs expected", ""]
    for it, v in ITEMS.items():
        lines += [f"## {it} ({v['kind']}, {v['side']})", f"expected: {v['O']}",
                  f"- fact: {pr[it].get('fact', '-')}", f"- L: {C.clean(layer_text(pr, it))}", ""]
    (O / "texts.md").write_text("\n".join(lines))
    print("texts done")


def inputs():
    import r39b_inputs as C
    pr = json.load(open(O / "pred.json"))
    for arm in ("S", "L", "O"):
        for it, v in ITEMS.items():
            d = O / f"inputs_{arm}" / it
            d.mkdir(parents=True, exist_ok=True)
            for fn, p in (("none.mp4", O / "edit" / it / "none.mp4"), ("src.mp4", R / v["src"] / "src.mp4")):
                if not (d / fn).exists():
                    os.symlink(p.resolve(), d / fn)
            tail = {"S": "", "L": " " + C.clean(layer_text(pr, it)), "O": " " + v["O"]}[arm]
            (d / "prompt.txt").write_text(v["state"] + tail)
            json.dump({"pair": it, "t_e": 8, "frames": 96, "arm": f"r50 {arm}", "kind": f"{v['kind']}-{v['side']}"},
                      open(d / "meta.json", "w"))
    print("inputs done")


if __name__ == "__main__":
    {"frames": frames, "edit": R44.edit, "cands": R48.cands, "pick": R48.pick, "rewarp": rewarp, "write": write,
     "contact": contact, "pred": pred, "texts": texts, "inputs": inputs}[sys.argv[1]]()
