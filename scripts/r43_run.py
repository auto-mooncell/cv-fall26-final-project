"""Round 43: a measured contact fact in the elicitation layer (PF3 = PF2 + one sentence computed from the original video).
  contact (no GPU): for every item, motion in the ORIGINAL continuation (window frames 12-95 of src.mp4; frame-to-frame
                    difference at 240x136, blurred, threshold 18 / 255, opened) is intersected with the edit region (the
                    box the user changed, widened by 4 px at 240x136). First window frame k with >= 20 moving pixels in
                    it -> contact (t = (k - 11) / 24 s is stored but not used: timing was unreliable at the look).
                    -> runs/r43/contact.json + a check sheet runs/r43/contact_check.jpg
  pred    (cosmos25): PF3 texts (Qwen3.5-27B, the same images as PF2) -> runs/r43/pred.json
  blind   (no GPU):   PF2 / PF3 texts shuffled per item -> runs/r43/blind.txt, key runs/r43/blind_key.json
Usage: python r43_run.py contact|pred|blind"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

R = Path("/path/to/project")
O = R / "runs/r43"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402
import r38_run as R38  # noqa: E402
import r40_run as R40  # noqa: E402
import r41_run as R41  # noqa: E402

S = 4  # 960x544 -> 240x136
THR, PAD, CNT = 18, 4, 20


def regions():
    out = {e: v[1] for e, v in R37.E.items()}
    out.update({n: v[1] for n, v in R38.N.items()})
    out.update({w: v[1] for w, v in R40.W.items()})
    out.update({w: v[1] for w, v in R41.FRESH.items()})
    return out


def kind(words):
    return "insert" if words.startswith(("added", "put", "replaced")) else "removal"


def motion(v):
    """v: (96, 544, 960, 3) uint8 -> (96, 136, 240) bool motion masks (frame k vs k - 1)"""
    g = [np.asarray(Image.fromarray(f).convert("L").resize((240, 136), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1)),
                    dtype=np.int16) for f in v]
    m = np.zeros((len(g), 136, 240), bool)
    for k in range(1, len(g)):
        d = np.abs(g[k] - g[k - 1]) > THR
        # opening with a 3x3 cross: drop single-pixel noise
        e = d & np.roll(d, 1, 0) & np.roll(d, -1, 0) & np.roll(d, 1, 1) & np.roll(d, -1, 1)
        m[k] = e | (np.roll(e, 1, 0) | np.roll(e, -1, 0) | np.roll(e, 1, 1) | np.roll(e, -1, 1)) & d
    return m


def contact():
    O.mkdir(parents=True, exist_ok=True)
    reg = regions()
    out, tiles = {}, []
    for n, (ed, src, state, words, certain) in R41.items().items():
        v = R37.read(src)
        m = motion(v)
        x0, y0, x1, y1 = [int(round(c / S)) for c in reg[n]]
        x0, y0, x1, y1 = max(0, x0 - PAD), max(0, y0 - PAD), min(240, x1 + PAD), min(136, y1 + PAD)
        cnt = [int(m[k, y0:y1, x0:x1].sum()) for k in range(len(m))]
        hit = next((k for k in range(12, len(m)) if cnt[k] >= CNT), None)
        t = None if hit is None else round((hit - 11) / 24, 2)
        out[n] = {"kind": kind(words), "words": words, "region": reg[n], "first_frame": hit, "t": t,
                  "max_count": max(cnt[12:])}
        im = Image.fromarray(v[hit if hit is not None else 40]).resize((320, 181))
        dr = ImageDraw.Draw(im)
        dr.rectangle([c / 3 for c in reg[n]], outline=(255, 0, 0) if hit is not None else (0, 255, 0), width=2)
        dr.text((3, 2), f"{n} {out[n]['kind']} t={t}", fill=(255, 255, 0))
        tiles.append(np.asarray(im))
        print(n, out[n], flush=True)
    json.dump(out, open(O / "contact.json", "w"), indent=1)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)]
    Image.fromarray(np.concatenate(rows, 0)).save(O / "contact_check.jpg", quality=85)
    print("contact done")


def fact(c):
    if c["t"] is None:
        return "Measured in the original video: no moving object reaches the area the user changed during the next 3.5 seconds."
    return "Measured in the original video: a moving object reaches the area the user changed during the next 3.5 seconds."


def pred():
    import r31_predict as P
    vlm = P.VLM("qwen35")
    con = json.load(open(O / "contact.json"))
    f = O / "pred.json"
    out = json.load(open(f)) if f.exists() else {}
    sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
    for n, (ed, src, state, words, _) in R41.items().items():
        if n in out:
            continue
        v, fv = R37.read(ed), R37.read(src)
        ims = [sz(v[j]) for j in R38.WIN] + [sz(fv[min(j, len(fv) - 1)]) for j in R38.FACT]
        q = R41.QPF2.format(scene=state, edit=words).replace("\nAnswer in three short steps.",
                                                               "\n" + fact(con[n]) + "\nAnswer in three short steps.")
        out[n] = {"PF3": vlm.ask(ims, q, max_new=600)}
        json.dump(out, open(f, "w"), indent=1)
        print(n, json.dumps(out[n])[:300], flush=True)
    print("pred done")


def blind():
    import r39b_inputs as C
    new = json.load(open(O / "pred.json"))
    old = json.load(open(R / "runs/r41/pred.json"))
    rng = random.Random(43)
    key, lines = {}, []
    for n in R41.items():
        texts = {"PF3": new[n]["PF3"], "PF2": old[n]["PF2"]}
        arms = sorted(texts)
        rng.shuffle(arms)
        key[n] = {chr(97 + i): a for i, a in enumerate(arms)}
        lines.append(f"== {n}")
        lines += [f"  {chr(97 + i)}: {C.clean(texts[a])}" for i, a in enumerate(arms)]
    (O / "blind.txt").write_text("\n".join(lines) + "\n")
    json.dump(key, open(O / "blind_key.json", "w"), indent=1)
    print("blind done")


if __name__ == "__main__":
    {"contact": contact, "pred": pred, "blind": blind}[sys.argv[1]]()
