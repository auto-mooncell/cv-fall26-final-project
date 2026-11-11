"""Baseline comparison page data (rounds 51 + 57, unblinded): for each of the 27 edits of rounds 49 / 50a / 50b, the
original, the edited frame 11, the layer text, the expected outcome, one clip per method at seed 42 (mp4 files in demo/v/) (fixed in advance,
no picking) and every method's blind labels over seeds 42 / 2 / 3. Also recomputes the lenient score table from the
labels, so the page numbers can be checked against runs/r51/score.json and RESEARCH.md.
Fills the template's __DATA__ / __TABLE__ -> runs/r51/demo/compare.html. Usage (venv cosmos25): python demo_cmp_data.py TPL"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r39b_inputs as T  # noqa: E402  (clean)
import r44_html as H  # noqa: E402  (mp4)
import r51_common as C  # noqa: E402

SEEDS = ("42", "2", "3")
OK = "cs"   # lenient, as in the recorded headline numbers
CAT = {"rm": "remove-hit", "null": "remove-null", "on": "insert-on", "off": "insert-off"}
METHODS = {   # page order; which edit kinds each method was run on (per the authors' intended use)
    "L": ("ours", "remove insert"), "S": ("h3", "remove insert"), "Kiwi": ("kiwi", "remove insert"),
    "VACE": ("vace", "remove insert"), "Copy": ("copy", "insert"), "VOID": ("void", "remove"),
    "MiniMax": ("minimax", "remove"), "Lucy": ("lucy", "remove insert"), "StreamEdit": ("streamedit", "remove insert")}


VDIR = C.O / "demo" / "v"


def clip(name, frames):
    """write the small mp4 next to the page (an inline page would exceed the 16 MB artifact limit); return its path"""
    VDIR.mkdir(parents=True, exist_ok=True)
    (VDIR / f"{name}.mp4").write_bytes(base64.b64decode(H.mp4(frames).split(",", 1)[1]))
    return f"v/{name}.mp4"


def cat(item):
    for suf, c in CAT.items():
        if item.endswith(suf):
            return c
    raise ValueError(item)


def jpg(a):
    b = io.BytesIO()
    Image.fromarray(a).resize((480, 272), Image.LANCZOS).save(b, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def labels():
    """{id: {method: {seed: c/w/s}}} from the three blind-label files and their keys"""
    out = {}
    for rnd in ("r49", "r50", "r50b"):
        key, lab = json.load(open(R / "runs" / rnd / "blind_key.json")), json.load(open(R / "runs" / rnd / "labels_clips.json"))
        for it, s in lab.items():
            if it.startswith("_"):
                continue
            for i, ch in enumerate(s):
                arm, seed = key[it][chr(65 + i)].split("_s")
                if arm in ("L", "S"):
                    out.setdefault(f"{rnd}_{it}", {}).setdefault(arm, {})[seed] = ch
    name = {v[0]: k for k, v in METHODS.items()}
    for rnd, form in (("r51", "str"), ("r57", "dict")):
        key, lab = json.load(open(R / "runs" / rnd / "blind_key.json")), json.load(open(R / "runs" / rnd / "labels_baselines.json"))
        for i, v in lab.items():
            if i.startswith("_") or i not in key:
                continue
            pairs = enumerate(v) if form == "str" else ((ord(L) - 65, ch) for L, ch in v.items())
            for j, ch in pairs:
                m, seed = key[i][chr(65 + j)].split("_s")
                out.setdefault(i, {}).setdefault(name[m], {})[seed] = ch
    for i, d in out.items():   # Copy is deterministic and was labelled once (seed 42): it stands for all three seeds
        if "Copy" in d:
            d["Copy"] = {s: d["Copy"]["42"] for s in SEEDS}
    return out


def table(its, lab):
    t = {}
    for i in its:
        c = cat(i.split("_", 1)[1])
        for m, seeds in lab[i].items():
            for k in (c, "all"):
                e = t.setdefault(m, {}).setdefault(k, [0, 0])
                e[0] += sum(ch in OK for ch in seeds.values())
                e[1] += len(seeds)
    return t


def main():
    its = C.items()
    its = {i: v for i, v in its.items() if v["round"] in ("r49", "r50", "r50b")}
    lab = labels()
    tab = table(its, lab)
    for m, d in tab.items():
        print(m, d, flush=True)
    out = []
    for i, v in its.items():
        rnd, it = v["round"], v["item"]
        pred = json.load(open(Path(v["rdir"]) / "pred.json"))[it]
        gen = {}
        for m, (d, kinds) in METHODS.items():
            if v["kind"] not in kinds.split():
                continue
            if m in ("L", "S"):
                p = Path(v["rdir"]) / f"h3_{m}" / f"{it}__f3_s42.npz"
            else:
                p = C.O / d / f"{i}__s42.npz"
            gen[m] = clip(f"{i}__{m}", np.load(p)["gen"])
        out.append({
            "id": i, "round": rnd, "item": it, "kind": v["kind"], "cat": cat(it), "edit": v["words"],
            "L": T.clean(pred["PF2"] if v["kind"] == "remove" else pred["PF4"]), "O": v["O"],
            "orig": clip(f"{i}__orig", C.src(v)), "frame": jpg(C.none(v)[11]),
            "gen": gen, "lab": {m: lab[i][m] for m in gen},
        })
        print(i, {m: "".join(lab[i][m][s] for s in SEEDS) for m in gen}, flush=True)
    tpl = open(sys.argv[1], encoding="utf-8").read()
    o = C.O / "demo"
    o.mkdir(exist_ok=True)
    html = tpl.replace("__DATA__", json.dumps(out)).replace("__TABLE__", json.dumps(tab))
    (o / "compare.html").write_text(html, encoding="utf-8")
    print("size MB", round((o / "compare.html").stat().st_size / 1e6, 2))


if __name__ == "__main__":
    main()
