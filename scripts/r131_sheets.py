"""Round 131 blind pages: one page per on-path insertion, rows ours (L), Kiwi, VACE, Copy (the paste itself), N (source);
shuffled rng 13131; key runs/r131/blind_key.json (sha256 committed before labels). Layout as r120_sheets.py; the zoom
follows the added object's box (fixed camera), frames around the mover's arrival (kstar)."""
import json, random, sys, textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).parent))
import r40_strips as S  # noqa: E402
import r120_sheets as Q  # noqa: E402
R = Path("/path/to/project")
O = R / "runs/r131"


def gen(p, src):
    if p == Q.SRC:
        return src
    if p.endswith(".npy"):
        return np.load(p)
    z = np.load(p); g = z["gen"] if "gen" in z.files else z[z.files[0]]
    return np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BILINEAR)) for f in g])


def main():
    items = json.load(open(O / "items.json"))
    pg = {}
    for it in sorted(items):
        rows = {str(O / "h3_L" / f"{it}__f3_s42.npz"): ["L_s42"], str(O / "kiwi" / f"r131_{it}__s42.npz"): ["K_s42"],
                str(O / "vace" / f"r131_{it}__s42.npz"): ["VACE_s42"], str(O / "edit" / it / "none.npy"): ["COPY_s42"], Q.SRC: ["N_s42"]}
        miss = [f for f in rows if f != Q.SRC and not Path(f).exists()]
        if miss:
            print("missing", it, miss); sys.exit(1)
        pg[it] = rows
    kf = O / "blind_key.json"
    if kf.exists():
        key = json.load(open(kf))
    else:
        rng = random.Random(13131); key = {}
        for p in sorted(pg):
            rows = sorted(pg[p].items(), key=lambda kv: kv[1]); rng.shuffle(rows)
            key[p] = {chr(65 + j): {"file": f, "arms": a} for j, (f, a) in enumerate(rows)}
        json.dump(key, open(kf, "w"), indent=1)
    (O / "blind").mkdir(exist_ok=True)
    for p in sorted(key):
        v = items[p]
        if (O / "blind" / f"zoom_{p}.jpg").exists():
            continue
        src = np.load(O / "edit" / p / "src.npy"); none = np.load(O / "edit" / p / "none.npy")
        clips = {L: gen(r["file"], src) for L, r in key[p].items()}
        rows = [S.row(src, f"{p} ORIGINAL"), S.row(none, f"{p} INPUT (on)")] + [S.row(clips[L], L) for L in sorted(clips)]
        t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill("edit: " + v["words"] + " | expected: " + v["O"], 260), fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(O / "blind" / f"sheet_{p}.jpg", quality=80)
        k0 = int(v.get("kstar", 30))
        ks = [11] + [int(np.clip(k0 - 12 + 4 * j, 12, 94)) for j in range(8)] + [95]
        zr = [Q.zoom_row(src, v["box"], ks, f"{p} ORIGINAL"), Q.zoom_row(none, v["box"], ks, "INPUT")] + [Q.zoom_row(clips[L], v["box"], ks, L) for L in sorted(clips)]
        hdr = Image.new("RGB", (zr[0].shape[1], 16), (20, 20, 20))
        ImageDraw.Draw(hdr).text((4, 2), "frames " + " ".join(map(str, ks)), fill=(0, 255, 255))
        Image.fromarray(np.concatenate([np.asarray(hdr)] + zr, 0)).save(O / "blind" / f"zoom_{p}.jpg", quality=85)
        print("page", p, flush=True)
    print("pages", len(key), flush=True)


if __name__ == "__main__":
    main()
