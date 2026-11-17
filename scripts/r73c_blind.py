"""Rounds 73s + 132 blind pages, one page per round-73 edit ("<item>C"): rows workflow (router v2: Z where it rendered,
L for FBnull / HKrm / SPrm, MiniMax where v2 does not render) seeds 42 / 2 / 3, MiniMax seeds 42 / 2 / 3, ROSE s42, VOID s42,
N (source); identical files share one row; shuffled rng 13232; key runs/r73/blind_key_C.json (sha256 committed before labels).
Layout and camera-following zoom as scripts/r73_blind.py."""
import json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import textwrap
sys.path.insert(0, str(Path(__file__).parent))
import r40_strips as S  # noqa: E402
import r73_blind as B  # noqa: E402
R = Path("/path/to/project")
O = R / "runs/r73"


def main():
    items = json.load(open(O / "items.json"))
    v1 = json.load(open(R / "runs/r74/route_r73.json"))
    ct = json.load(open(R / "runs/r128/contact_r73.json"))
    pg = {}
    for i in sorted(ct):
        x = ct[i]
        v2 = (x["d0.3"]["run"] >= 2) if x["key"] else bool(v1[i]["hit"])
        rows = {}
        for s in ("42", "2", "3"):
            mm = O / "minimax" / f"r73_{i}__s{s}.npz"
            if v2:
                rp = O / ("h3_Z" if v1[i].get("route") == "L" else "h3_L") / f"{i}__f3_s{s}.npz"
            else:
                rp = mm
            rows.setdefault(str(rp), []).append(f"W_s{s}")
            rows.setdefault(str(mm), []).append(f"MM_s{s}")
        rows.setdefault(str(O / "rose" / f"r73_{i}__s42.npz"), []).append("ROSE_s42")
        rows.setdefault(str(O / "void" / f"r73_{i}__s42.npz"), []).append("VOID_s42")
        rows[B.SRC] = ["N_s42"]
        miss = [f for f in rows if f != B.SRC and not Path(f).exists()]
        if miss:
            print("missing", i, miss); sys.exit(1)
        pg[i + "C"] = rows
    kf = O / "blind_key_C.json"
    if kf.exists():
        key = json.load(open(kf))
    else:
        rng = random.Random(13232)
        key = {}
        for p in sorted(pg):
            rows = sorted(pg[p].items(), key=lambda kv: kv[1])
            rng.shuffle(rows)
            key[p] = {chr(65 + j): {"file": f, "arms": a} for j, (f, a) in enumerate(rows)}
        json.dump(key, open(kf, "w"), indent=1)
    (O / "blindC").mkdir(exist_ok=True)
    for p in sorted(key):
        it = p[:-1]; v = items[it]
        if (O / "blindC" / f"zoom_{p}.jpg").exists():
            continue
        ed = O / "edit" / it
        src = np.load(ed / "src.npy"); none = np.load(ed / "none.npy")
        H = B.fixH(np.load(ed / "H.npy")) if (ed / "H.npy").exists() else None
        box = json.loads(v["box"]) if isinstance(v["box"], str) else v["box"]
        clips = {L: B.gen(r["file"], src) for L, r in key[p].items()}
        rows = [S.row(src, f"{p} ORIGINAL"), S.row(none, f"{p} INPUT ({v['side']})")] + [S.row(clips[L], L) for L in sorted(clips)]
        t = Image.new("RGB", (rows[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill("expected: " + v["O"], 260), fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rows + [np.asarray(t)], 0)).save(O / "blindC" / f"sheet_{p}.jpg", quality=80)
        k0 = int(v.get("khit") or v.get("kstar") or 30)
        ks = [11] + [int(np.clip(k0 - 6 + 6 * j, 12, 94)) for j in range(8)] + [95]
        zr = [B.zoom_row(src, box, ks, f"{p} ORIGINAL", H), B.zoom_row(none, box, ks, "INPUT", H)] + [B.zoom_row(clips[L], box, ks, L, H) for L in sorted(clips)]
        hdr = Image.new("RGB", (zr[0].shape[1], 16), (20, 20, 20))
        ImageDraw.Draw(hdr).text((4, 2), "frames " + " ".join(map(str, ks)), fill=(0, 255, 255))
        Image.fromarray(np.concatenate([np.asarray(hdr)] + zr, 0)).save(O / "blindC" / f"zoom_{p}.jpg", quality=85)
        print("page", p, len(clips), flush=True)
    print("pages", len(key), flush=True)


if __name__ == "__main__":
    main()
