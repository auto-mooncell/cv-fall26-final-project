"""Round 73 blind pages (pre-registration + Z amendment): one page per edit, seed 42, rows L / Z / MM / EE / K / N (source),
arms sharing a file share one row; shuffled with rng 7373; key runs/r73/blind_key.json written once (sha256 committed
before labels). Zoom follows the removed object's box with each clip's camera estimate (H: frame 11 -> k; singular frames
take the nearest valid one). -> runs/r73/blind/{sheet,zoom}_<item>.jpg. Layout as r120_sheets.py (round-82 / 120)."""
import json, random, sys, textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).parent))
import r40_strips as S  # noqa: E402

R = Path("/path/to/project")
O = R / "runs/r73"
SRC = "__source__"


def gen(p, src):
    if p == SRC:
        return src
    z = np.load(p)
    g = z["gen"] if "gen" in z.files else z[z.files[0]]
    return np.stack([np.asarray(Image.fromarray(f).resize((src.shape[2], src.shape[1]), Image.BILINEAR)) for f in g])


def fixH(H):
    H = np.array(H, dtype=np.float64)
    bad = [k for k in range(len(H)) if not np.isfinite(H[k]).all() or abs(np.linalg.det(H[k])) < 1e-9]
    good = [k for k in range(len(H)) if k not in bad]
    for k in bad:
        H[k] = H[min(good, key=lambda j: abs(j - k))] if good else np.eye(3)
    return H


def zoom_row(fv, box, ks, lab, H):
    W, Hh = fv.shape[2], fv.shape[1]
    cells = []
    for k in ks:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if H is not None:
            q = H[min(k, len(H) - 1)] @ np.array([cx, cy, 1.0])
            cx, cy = q[0] / q[2], q[1] / q[2]
        x0, y0 = int(np.clip(cx - 150, 0, W - 300)), int(np.clip(cy - 100, 0, Hh - 200))
        cells.append(fv[min(k, len(fv) - 1)][y0:y0 + 200, x0:x0 + 300])
    im = Image.fromarray(np.concatenate(cells, 1))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
    d.text((3, 2), lab, fill=(255, 255, 0))
    return np.asarray(im)


def main():
    items = json.load(open(O / "items.json"))
    rt = json.load(open(R / "runs/r74/route_r73.json"))
    its = sorted(i for i in items if not items[i].get("dropped") and (O / "h3_L" / f"{i}__f3_s42.npz").exists())
    pg = {}
    for i in its:
        f = {"L": O / "h3_L" / f"{i}__f3_s42.npz", "MM": O / "minimax" / f"r73_{i}__s42.npz",
             "EE": O / "effecterase" / f"r73_{i}__s42.npz", "K": O / "kiwi" / f"r73_{i}__s42.npz"}
        route = rt.get(i, {}).get("route")
        f["Z"] = O / "h3_Z" / f"{i}__f3_s42.npz" if route == "L" else (f["MM"] if route == "MM" else None)
        rows = {}
        for a, p in f.items():
            if p is not None and Path(p).exists():
                rows.setdefault(str(p), []).append(f"{a}_s42")
        rows[SRC] = ["N_s42"]
        pg[i] = rows
    kf = O / "blind_key.json"
    if kf.exists():
        key = json.load(open(kf))
    else:
        rng = random.Random(7373)
        key = {}
        for p in sorted(pg):
            rows = sorted(pg[p].items(), key=lambda kv: kv[1])
            rng.shuffle(rows)
            key[p] = {chr(65 + j): {"file": fl, "arms": a} for j, (fl, a) in enumerate(rows)}
        json.dump(key, open(kf, "w"), indent=1)
    (O / "blind").mkdir(exist_ok=True)
    for p in sorted(key):
        v = items[p]
        if (O / "blind" / f"zoom_{p}.jpg").exists():
            continue
        ed = O / "edit" / p
        src = np.load(ed / "src.npy")
        none = np.load(ed / "none.npy")
        H = fixH(np.load(ed / "H.npy")) if (ed / "H.npy").exists() else None
        box = json.loads(v["box"]) if isinstance(v["box"], str) else v["box"]
        clips = {L: gen(r["file"], src) for L, r in key[p].items()}
        rows = [S.row(src, f"{p} ORIGINAL"), S.row(none, f"{p} INPUT ({v['side']})")]
        rows += [S.row(clips[L], L) for L in sorted(clips)]
        t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill("expected: " + v["O"], 260), fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(O / "blind" / f"sheet_{p}.jpg", quality=80)
        k0 = int(v.get("khit") or v.get("kstar") or 30)
        ks = [11] + [int(np.clip(k0 - 6 + 6 * j, 12, 94)) for j in range(8)] + [95]
        zr = [zoom_row(src, box, ks, f"{p} ORIGINAL", H), zoom_row(none, box, ks, "INPUT", H)]
        zr += [zoom_row(clips[L], box, ks, L, H) for L in sorted(clips)]
        hdr = Image.new("RGB", (zr[0].shape[1], 16), (20, 20, 20))
        ImageDraw.Draw(hdr).text((4, 2), "frames " + " ".join(map(str, ks)), fill=(0, 255, 255))
        Image.fromarray(np.concatenate([np.asarray(hdr)] + zr, 0)).save(O / "blind" / f"zoom_{p}.jpg", quality=85)
        print("page", p, len(clips), flush=True)
    print("pages", len(key), flush=True)


if __name__ == "__main__":
    main()
