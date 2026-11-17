"""Round 134h parts B / C (before any human label): B = 8 moving-camera removals from round 73 (4 hit + 4 null, rng 13421),
candidates = the rows of round-73 page C at seed 42 (workflow W, MiniMax, ROSE, VOID, source; shared files shown once);
C = 8 consequential additions from round 131 (rng 13431), candidates ours L, Kiwi, VACE, Copy, source.
Letters shuffled per page (rng 13422 / 13432). -> runs/r134h/package/{bNN,cNN}/, items_BC.json, key_BC.json"""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import r134h as A  # noqa: E402
R = Path("/path/to/project"); O = R / "runs/r134h"


def load(p, src):
    if p == "__source__":
        return src
    if str(p).endswith(".npy"):
        return np.load(p)
    z = np.load(p); return z["gen"] if "gen" in z.files else z[z.files[0]]


def main():
    pages, key = [], {}
    it73 = json.load(open(R / "runs/r73/items.json")); kc = json.load(open(R / "runs/r73/blind_key_C.json"))
    ids = sorted(p[:-1] for p in kc)
    rng = random.Random(13421)
    hit = sorted(i for i in ids if it73[i]["side"] == "hit"); null = sorted(i for i in ids if it73[i]["side"] == "null")
    rng.shuffle(hit); rng.shuffle(null)
    pickB = hit[:4] + null[:4]; rng.shuffle(pickB)
    r2 = random.Random(13422)
    for k, it in enumerate(pickB):
        rows = {}
        for L, x in kc[it + "C"].items():
            a42 = [a for a in x["arms"] if a.endswith("_s42")]
            if a42:
                rows.setdefault(x["file"], []).extend(a42)
        files = sorted(rows); r2.shuffle(files)
        page = f"b{k + 1:02d}"; d = O / "package" / page; d.mkdir(parents=True, exist_ok=True)
        src = np.load(R / "runs/r73/edit" / it / "src.npy"); none = np.load(R / "runs/r73/edit" / it / "none.npy")
        A.mp4(src, d / "orig.mp4", 24); A.mp4(none, d / "input.mp4", 24)
        key[page] = {"item": it, "set": "r73", "side": it73[it]["side"], "letters": {}}
        for j, f in enumerate(files):
            L = chr(65 + j); key[page]["letters"][L] = rows[f]
            A.mp4(load(f, src), d / f"{L}.mp4", 24)
        pages.append({"page": page, "edit": it73[it]["words"][0].upper() + it73[it]["words"][1:].rstrip("."), "side": it73[it]["side"],
                      "expected": it73[it]["O"], "letters": [chr(65 + j) for j in range(len(files))]})
        print(page, it, len(files), flush=True)
    it131 = json.load(open(R / "runs/r131/items.json")); k131 = json.load(open(R / "runs/r131/blind_key.json"))
    ids = sorted(k131); rng = random.Random(13431); rng.shuffle(ids)
    r3 = random.Random(13432)
    for k, it in enumerate(ids[:8]):
        rows = {x["file"]: x["arms"] for x in k131[it].values()}
        files = sorted(rows); r3.shuffle(files)
        page = f"c{k + 1:02d}"; d = O / "package" / page; d.mkdir(parents=True, exist_ok=True)
        src = np.load(R / "runs/r131/edit" / it / "src.npy")
        A.mp4(src, d / "orig.mp4", 24)
        key[page] = {"item": it, "set": "r131", "side": "on", "letters": {}}
        for j, f in enumerate(files):
            L = chr(65 + j); key[page]["letters"][L] = rows[f]
            A.mp4(load(f, src), d / f"{L}.mp4", 24)
        w = it131[it]["words"]
        pages.append({"page": page, "edit": w[0].upper() + w[1:], "side": "add, in path", "expected": it131[it]["O"],
                      "letters": [chr(65 + j) for j in range(len(files))], "noinput": True})
        print(page, it, len(files), flush=True)
    json.dump(pages, open(O / "package" / "items_BC.json", "w"), indent=1, ensure_ascii=False)
    json.dump(key, open(O / "key_BC.json", "w"), indent=1)
    print("pages", len(pages))


if __name__ == "__main__":
    main()
