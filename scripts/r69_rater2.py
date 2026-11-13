"""Round 69 amendment 2: a second blind rater for every past blind set = fresh assistant contexts that never saw the
round, its keys or its labels. They label the original sheets (copied to runs/r69/rater2/sheets/<set>/) with the same
definitions and expected outcomes the first labeller had (runs/r69/rater2/sets/<set>.md, built from the judge clip lists).
  prep [SET..]   -> runs/r69/rater2/{sheets/<set>/, sets/<set>.md}
  collect        runs/r69/rater2/labels/<set>.txt -> runs/r69/judge/raw_r2/g/<set>/<cid>.json (scored by r69_score.py
                 with R69_RAW=raw_r2)"""
import json
import shutil
import sys
from pathlib import Path

R = Path("/path/to/project")
J = R / "runs/r69/judge"
O = R / "runs/r69/rater2"
SHEETS = {  # set -> (sheet dir, glob(s), layout text, label line format)
    "r49": ("runs/r49/blind", ["sheet_*.jpg", "zoom_*.jpg"], "letter"),
    "r50": ("runs/r50/blind", ["sheet_*.jpg", "zoom_*.jpg"], "letter"),
    "r50b": ("runs/r50b/blind", ["sheet_*.jpg", "zoom_*.jpg", "late_*.jpg"], "letter"),
    "r51": ("runs/r51/blind", ["sheet_*.jpg", "zoom_*.jpg"], "letter"),
    "r57": ("runs/r57/blind", ["sheet_*.jpg", "zoom_*.jpg"], "letter"),
    "r64": ("runs/r64/blind", ["sheet_*.jpg", "zoom_*.jpg"], "letter"),
    "r56": ("runs/r56/blind", ["sheet_*.jpg"], "letter"),
    "r53": ("runs/r53/blind", ["*.jpg"], "numbered"),
    "r53b": ("runs/r53b/blind", ["*.jpg"], "numbered"),
    "r59": ("runs/r59/blind", ["*.jpg"], "numbered"),
    "r52b": ("runs/r52/blind52b", ["*.jpg"], "block"),
    "r58": ("runs/r58/blind58", ["*.jpg"], "block"),
    "r58B": ("runs/r58/blind58B", ["*.jpg"], "block"),
    "r58C": ("runs/r58/blind58C", ["*.jpg"], "block"),
    "r58E": ("runs/r58/blind58E", ["*.jpg"], "block"),
    "r58F": ("runs/r58f/blind58F", ["*.jpg"], "block"),
    "r58G": ("runs/r58g/blind58G", ["*.jpg"], "block4"),
}
LAYOUT = {
    "letter": ("Per item there is a full sheet `sheet_<item>.jpg` and (for most items) a zoom sheet `zoom_<item>.jpg` "
               "(r50b also `late_<item>.jpg`, larger late-frame views). Rows: `<item> ORIGINAL` = the source video, "
               "`INPUT` = the edited start the method received (the edit applied at the edit frame, original motion), then "
               "candidate rows labelled with letters A, B, C, ... in shuffled order. Frames run left to right in time; the "
               "full sheet footer gives the expected outcome. Label line: `<item> <letter> <c|s|w> [note]`."),
    "numbered": ("Each sheet `<item>.jpg` (r53: `<item>_<k>.jpg`, three sheets per item with rows 1-10, 11-20, 21-30) has "
                 "rows `src` = the source video, `ed` = the edited input the method was given, then numbered candidate rows. "
                 "Label line: `<item> <number> <c|s|w> [note]` (for r59 the item is the sheet name, e.g. `r49_IB2on`)."),
    "block": ("Each sheet `NN.jpg` has a header with the sheet number and the instruction. The upper block shows full "
              "frames, the lower block (below a white line) a zoom on the edited object's region, same frames. Rows: `src` "
              "= the source video, then numbered candidate rows 1, 2, ... in shuffled order. Label line: "
              "`<NN> <row> <c|s|w> [note]`."),
    "block4": ("Each sheet `NN.jpg` has a header with the sheet number, the instruction and the frame numbers, then four "
               "blocks separated by white lines: full frames (first half of the clip), zoom on the object's region (first "
               "half), full frames (second half), zoom (second half). Rows: `src` = the source video, then candidate rows "
               "1, 2, 3 in shuffled order. Label line: `<NN> <row> <c|s|w> [note]`."),
}


def prep():
    for st in sys.argv[2:] or list(SHEETS):
        d, globs, lay = SHEETS[st]
        dst = O / "sheets" / st
        dst.mkdir(parents=True, exist_ok=True)
        files = sorted({p for g in globs for p in (R / d).glob(g)})
        for p in files:
            if not (dst / p.name).exists():
                shutil.copy(p, dst / p.name)
        clips = [c for c in json.load(open(J / "clips" / f"{st}.json")) if c["arm"] != "NULL"]
        items = {}
        for c in clips:
            items.setdefault(c["item"], {"instr": c["instr"], "expected": c["expected"], "side": c.get("side", ""),
                                         "rows": []})["rows"].append(str(c["row"]))
        key = None
        if lay.startswith("block"):
            key = list(json.load(open(R / d / "key.json")))
        lines = [f"# Set {st}: {len(clips)} candidate rows to label", "", "## Sheets", LAYOUT[lay], "",
                 f"Files (in `runs/r69/rater2/sheets/{st}/`): " + ", ".join(p.name for p in files), "",
                 "## Label definitions for this set", clips[0]["rules"], "", "## Items"]
        for it, v in items.items():
            name = f"sheet {key.index(it):02d}" if key else f"item {it}"
            lines.append(f"- **{name}**: edit: {v['instr']} Expected outcome: {v['expected']} {v['side']} "
                         f"Rows to label: {' '.join(v['rows'])}.")
        (O / "sets").mkdir(parents=True, exist_ok=True)
        (O / "sets" / f"{st}.md").write_text("\n".join(lines) + "\n")
        print(st, len(files), "files", len(clips), "rows", flush=True)


def collect():
    for p in sorted((O / "labels").glob("*.txt")):
        st = p.stem
        d, _, lay = SHEETS[st]
        clips = {c["id"]: c for c in json.load(open(J / "clips" / f"{st}.json"))}
        key = list(json.load(open(R / d / "key.json"))) if lay.startswith("block") else None
        out = J / "raw_r2" / "g" / st
        out.mkdir(parents=True, exist_ok=True)
        n, bad = 0, []
        for ln in open(p):
            t = ln.split("#")[0].split()
            if ln.startswith("#") or len(t) < 3:
                continue
            lab = t[2].lower()
            cid = f"{key[int(t[0])]}__{int(t[1])}" if key else f"{t[0]}__{t[1]}"
            if cid not in clips or lab not in ("c", "s", "w"):
                bad.append(ln.strip())
                continue
            json.dump({"id": cid, "run": "g", "label": lab}, open(out / f"{cid}.json", "w"))
            n += 1
        need = sum(1 for c in clips.values() if c["arm"] != "NULL")
        print(st, "labels", n, "of", need, "bad", bad[:5], flush=True)


if __name__ == "__main__":
    {"prep": prep, "collect": collect}[sys.argv[1]]()
