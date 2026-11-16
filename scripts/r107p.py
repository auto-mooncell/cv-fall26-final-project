"""Round 107b: re-ask the F4 planner for the 5 SET ball_block cases whose planner sheets were built from broken tracks
(3 %-rule: the wood block had area 0 everywhere -> missing from the labels (heavy_ball) or frozen at (684, 394) in the
positions / kinematics (grippy_block ...)). Same pipeline as round 106 (r94 labelled keyframes -> r96 kinematics v2 ->
r106 grid sheet + positions + PROMPT4), tracks loaded with CR_MAX_FRAC=0.12, anonymous ids q000.. (shuffled; the map
is kept in runs/r107p/map.json, never in the ask folders).
  dump  -> runs/r107p/ask/qNNN/{keys_grid.jpg, prompt.txt}
  apply -> runs/r106/answers/<case>.json (old answers kept as runs/r107p/old_answers/) then r106.py score re-applies"""
import os
os.environ["CR_MAX_FRAC"] = "0.12"
os.environ["R96_V2"] = "1"
import json, random, shutil, sys
from pathlib import Path
R = Path("/path/to/project")
sys.path[:0] = [str(R / "scripts"), str(R / "src")]
O = R / "runs/r107p"
IDS = ["ball_block__edit_bouncy_block", "ball_block__edit_grippy_block", "ball_block__edit_heavy_ball",
       "ball_block__edit_heavy_block", "ball_block__edit_slow_ball"]


def dump():
    import r85, r94, r96, r106
    r94.O = O / "r94"
    sets = r85.sets()

    def cases():
        for i in IDS:
            case, why = r85.load85(sets[i])
            if case is not None:
                case.pop("src_raw", None)
                yield i, sets[i], case
    r94.cases = cases
    r94.frames()
    r96.kin("SET", str((O / "r94/vlm").relative_to(R)), str((O / "kin").relative_to(R)))
    rng = random.Random(1071)
    ids = IDS[:]
    rng.shuffle(ids)
    mp = {}
    if (O / "ask").exists():
        shutil.rmtree(O / "ask")
    for k, i in enumerate(ids):
        q = f"q{k:03d}"
        mp[q] = i
        d = O / "kin/vlm" / i
        b = json.load(open(d / "bodies.json"))
        case, _ = r85.load85(sets[i])
        bd = O / "ask" / q
        bd.mkdir(parents=True)
        r106.grid(d / "keys.jpg", bd / "keys_grid.jpg")
        pr = r106.PROMPT4.format(instr=b["instruction"], te=b["t_e"], tl=" and ".join(b["targets"]) or "?",
                                 labels=", ".join(b["labels"].values()))
        kin = (d / "kin.txt").read_text()
        (bd / "prompt.txt").write_text(r106.positions(case, b) + "\n\n" + kin + "\n\n" + pr)
        print(q, i, b["labels"], flush=True)
    json.dump(mp, open(O / "map.json", "w"), indent=1)


def apply():
    mp = json.load(open(O / "map.json"))
    (O / "old_answers").mkdir(exist_ok=True)
    for q, i in mp.items():
        a = O / "answers" / f"{q}.json"
        if not a.exists():
            print("missing", q); continue
        old = R / "runs/r106/answers" / f"{i}.json"
        if old.exists() and not (O / "old_answers" / f"{i}.json").exists():
            shutil.copy(old, O / "old_answers" / f"{i}.json")
        # bodies.json for r106 apply comes from runs/r96s2/vlm: point it at the corrected labels
        src = R / "runs/r96s2/vlm" / i
        bk = O / "old_vlm" / i
        if not bk.exists():
            shutil.copytree(src, bk, symlinks=True)
        for f in ("bodies.json", "keys.jpg", "kin.txt"):
            p = src / f
            if p.exists() or p.is_symlink():
                p.unlink()
            os.symlink(os.path.realpath(O / "kin/vlm" / i / f), p)
        shutil.copy(a, old)
        print(q, i, open(a).read().strip(), flush=True)


if __name__ == "__main__":
    {"dump": dump, "apply": apply}[sys.argv[1]]()
