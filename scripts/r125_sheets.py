"""Round 125 blind pages: per edit of round-69 set R one page, seed 42, rows Z / MM / ROSE / VOID / N (source); arms sharing
a file share one row (Z = MiniMax on MiniMax-routed items); rng 12512; key runs/r125/blind_key.json written once (sha256
committed before labels). Layout and zoom exactly as r120_sheets.py. -> runs/r125/blind/{sheet,zoom}_<item>.jpg"""
import json, random, sys, textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).parent))
import r40_strips as S  # noqa: E402
import r120_sheets as Q  # noqa: E402

R = Path("/path/to/project")
O = R / "runs/r125"
S69 = R / "runs/r69/rm"


def gen(p, src):
    if p == Q.SRC:
        return src
    z = np.load(p)
    g = z["gen"] if "gen" in z.files else z[z.files[0]]
    return np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BILINEAR)) for f in g])


def main():
    man = json.load(open(R / "runs/r120/manifest.json"))
    route = json.load(open(R / "runs/r120/route.json"))
    items = json.load(open(S69 / "items.json"))
    pg = {}
    for it in route:
        rows = {}
        for arm, p in (("Z", man["Z"]["42"][it]), ("MM", man["MM"]["42"][it]), ("ROSE", man["ROSE"]["42"][it]),
                       ("VOID", str(O / "void" / f"r69_{it}__s42.npz"))):
            rows.setdefault(p, []).append(f"{arm}_s42")
        rows[Q.SRC] = ["N_s42"]
        pg[it] = rows
    kf = O / "blind_key.json"
    if kf.exists():
        key = json.load(open(kf))
    else:
        rng = random.Random(12512)
        key = {}
        for p in sorted(pg):
            rows = sorted(pg[p].items(), key=lambda kv: kv[1])
            rng.shuffle(rows)
            key[p] = {chr(65 + j): {"file": f, "arms": a} for j, (f, a) in enumerate(rows)}
        json.dump(key, open(kf, "w"), indent=1)
    (O / "blind").mkdir(exist_ok=True)
    for p in sorted(key):
        v = items[p]
        if (O / "blind" / f"zoom_{p}.jpg").exists():
            continue
        src = np.load(S69 / "edit" / p / "src.npy")
        none = np.load(S69 / "edit" / p / "none.npy")
        clips = {L: gen(r["file"], src) for L, r in key[p].items()}
        rows = [S.row(src, f"{p} ORIGINAL"), S.row(none, f"{p} INPUT ({v['side']})")]
        rows += [S.row(clips[L], L) for L in sorted(clips)]
        t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill("expected: " + v["O"], 260), fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(O / "blind" / f"sheet_{p}.jpg", quality=80)
        box = json.loads(v["box"]) if isinstance(v["box"], str) else v["box"]
        k0 = int(v.get("kstar", 30))
        ks = [11] + [int(np.clip(k0 - 6 + 6 * j, 12, 94)) for j in range(8)] + [95]
        zr = [Q.zoom_row(src, box, ks, f"{p} ORIGINAL"), Q.zoom_row(none, box, ks, "INPUT")]
        zr += [Q.zoom_row(clips[L], box, ks, L) for L in sorted(clips)]
        hdr = Image.new("RGB", (zr[0].shape[1], 16), (20, 20, 20))
        ImageDraw.Draw(hdr).text((4, 2), "frames " + " ".join(map(str, ks)), fill=(0, 255, 255))
        Image.fromarray(np.concatenate([np.asarray(hdr)] + zr, 0)).save(O / "blind" / f"zoom_{p}.jpg", quality=85)
        print("page", p, len(clips), flush=True)
    print("pages", len(key), flush=True)


if __name__ == "__main__":
    main()
